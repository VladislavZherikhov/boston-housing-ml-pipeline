"""Запись результатов подбора, валидации и интерпретации в активный запуск MLflow"""

from copy import deepcopy

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import optuna.visualization.matplotlib as vis
import pandas as pd
import shap
import torch
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import learning_curve
from sklearn.pipeline import Pipeline

from config import config


def log_optuna_results(study: optuna.study.Study) -> None:
    """Сохраняет таблицу испытаний, десять лучших результатов и графики Optuna"""
    trials_df = study.trials_dataframe().sort_values(
        "value",
        ascending=study.direction.name == "MINIMIZE"
    )

    mlflow.log_text(
        trials_df.to_csv(index=False),
        "optuna/trials.csv"
    )

    mlflow.log_text(
        trials_df.head(10).to_csv(index=False),
        "optuna/top_10.csv"
    )

    common_params = list(
        optuna.search_space.intersection_search_space(study.trials)
    )

    plots = [
        ("optimization_history", vis.plot_optimization_history, {}),
        ("param_importances", vis.plot_param_importances, {}),
        ("parallel_coordinate", vis.plot_parallel_coordinate,
         {"params": common_params}),
        ("slice", vis.plot_slice, {}),
    ]

    for name, plot_func, kwargs in plots:
        plot_func(study, **kwargs)

        fig = plt.gcf()

        width = max(12, 3 * len(fig.axes)) if name == "slice" else 12
        fig.set_size_inches(width, 5)

        mlflow.log_figure(fig, f"optuna/{name}.png")

        plt.close(fig)


def log_cv_results(study: optuna.study.Study) -> None:
    """Сохраняет метрики по фолдам и сводные показатели лучшего испытания"""
    attrs = study.best_trial.user_attrs

    folds = pd.DataFrame({
        "train_mse": attrs["train_mse"],
        "val_mse": attrs["val_mse"],
        "fit_time": attrs["fit_time"],
        "score_time": attrs["score_time"]
    })

    folds.insert(0, "fold", range(1, len(folds) + 1))

    folds["gap"] = folds["val_mse"] - folds["train_mse"]

    mlflow.log_text(
        folds.to_csv(index=False),
        "evaluation/cv_results.csv"
    )

    mlflow.log_metrics({
        "cv_train_mse": folds["train_mse"].mean(),
        "cv_mse": folds["val_mse"].mean(),
        "cv_mse_std": folds["val_mse"].std(ddof=0),
        "cv_mse_min": folds["val_mse"].min(),
        "cv_mse_max": folds["val_mse"].max(),
        "cv_gap": folds["gap"].mean(),
        "cv_fit_time_mean": folds["fit_time"].mean(),
        "cv_score_time_mean": folds["score_time"].mean()
    })


def log_learning_curve(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> None:
    """Показывает, как меняется MSE с ростом обучающей выборки

    Для каждого размера выборки сохраняет среднее и стандартное отклонение
    ошибки по тем же фолдам, что использовались при подборе параметров
    """
    cfg = config.learning_curve

    sizes, train_scores, val_scores = learning_curve(
        pipeline,
        X,
        y,
        cv=splits,
        scoring="neg_mean_squared_error",
        train_sizes=list(cfg.train_sizes),
        shuffle=cfg.shuffle,
        random_state=cfg.random_state if cfg.shuffle else None,
        error_score="raise"
    )

    train_scores = -train_scores
    val_scores = -val_scores

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)

    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        sizes, train_mean,
        marker="o",
        color="royalblue",
        label="Train MSE"
    )

    ax.fill_between(
        sizes,
        train_mean - train_std,
        train_mean + train_std,
        color="royalblue",
        alpha=0.15
    )

    ax.plot(
        sizes, val_mean,
        marker="o",
        color="tomato",
        label="Validation MSE"
    )

    ax.fill_between(
        sizes,
        val_mean - val_std,
        val_mean + val_std,
        color="tomato",
        alpha=0.15
    )

    ax.set_title(f"Learning Curve — {config.model}")
    ax.set_xlabel("Training samples")
    ax.set_ylabel("MSE")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    mlflow.log_figure(
        fig,
        "evaluation/learning_curve.png"
    )

    plt.close(fig)

    curve_df = pd.DataFrame({
        "train_size": sizes,
        "train_mse_mean": train_mean,
        "train_mse_std": train_std,
        "val_mse_mean": val_mean,
        "val_mse_std": val_std
    })

    mlflow.log_text(
        curve_df.to_csv(index=False),
        "evaluation/learning_curve.csv"
    )

    for size, train, val in zip(sizes, train_mean, val_mean):

        mlflow.log_metrics(
            {
                "lc_train_mse": float(train),
                "lc_val_mse": float(val)
            },
            step=int(size)
        )


def log_shap_results(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> None:
    """Объясняет прогнозы на тестовой выборке и сохраняет важность признаков и графики SHAP"""
    # Последний шаг получает уже преобразованные данные. Все предыдущие шаги
    # берём из обученного Pipeline, чтобы сохранить порядок колонок и параметры
    model = pipeline.named_steps["model"]
    transform = pipeline[:-1]

    X_shap = pd.DataFrame(
        transform.transform(X_test),
        columns=transform.get_feature_names_out(),
        index=X_test.index
    )

    X_shap.columns = X_shap.columns.str.split("__", n=1).str[-1]

    if config.model in {"linear_regression", "lasso", "ridge", "elastic_net", "knn"}:

        background = transform.transform(X_train)

        if config.model == "knn":
            explainer = shap.PermutationExplainer(
                model.predict,
                background,
                seed=config.general.seed
            )

        else:
            explainer = shap.LinearExplainer(
                model,
                background
            )

    else:
        explainer = shap.TreeExplainer(model)

    shap_values = explainer(X_shap)
    log_shap_artifacts(X_shap, shap_values)


def log_dl_shap_results(
    model: torch.nn.Module,
    X_train_tensor: torch.Tensor,
    X_test_tensor: torch.Tensor,
    preprocessor: ColumnTransformer,
) -> None:
    """Объясняет тестовые прогнозы MLP с одним выходом относительно фона из train

    Тензоры уже прошли через обученный ColumnTransformer. Поэтому значения
    признаков на beeswarm показаны в масштабе входов сети. Вклады остаются
    в единицах целевой переменной, поскольку сеть предсказывает medv напрямую
    """
    shap_model = deepcopy(model).cpu().eval()

    size = min(config.shap.background_size, len(X_train_tensor))
    if size < 1:
        raise ValueError("Для SHAP нужен хотя бы один фоновый объект из train.")

    generator = torch.Generator().manual_seed(config.general.seed)
    indices = torch.randperm(len(X_train_tensor), generator=generator)[:size]
    background = X_train_tensor.cpu()[indices]
    X_explain = X_test_tensor.cpu()

    mlflow.log_params({"shap_explainer": "DeepExplainer", "shap_background_size": size})
    explainer = shap.DeepExplainer(shap_model, background)
    values = np.asarray(explainer.shap_values(X_explain))

    if values.ndim == 3:
        values = values.squeeze(axis=-1)

    names = [name.split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]
    X_shap = pd.DataFrame(X_explain.numpy(), columns=names)

    shap_values = shap.Explanation(
        values=values,
        base_values=np.full(len(X_shap), explainer.expected_value[0]),
        data=X_shap.to_numpy(),
        feature_names=names,
    )
    log_shap_artifacts(X_shap, shap_values)


def log_shap_artifacts(X_shap: pd.DataFrame, shap_values: shap.Explanation) -> None:
    """Сохраняет единый набор артефактов для классических моделей и MLP

    CSV и bar показывают среднюю величину вклада. Beeswarm дополнительно
    показывает направление влияния и разброс вкладов по отдельным объектам
    """

    shap_importance = pd.DataFrame({
        "feature": X_shap.columns,
        "importance": np.abs(shap_values.values).mean(axis=0)
    })

    shap_importance = shap_importance.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    mlflow.log_text(
        shap_importance.to_csv(index=False),
        "shap/importance.csv"
    )

    plots = [
        ("bar", shap.plots.bar),
        ("beeswarm", shap.plots.beeswarm)
    ]

    for name, plot_func in plots:

        plot_func(
            shap_values,
            max_display=config.shap.max_display,
            show=False
        )

        fig = plt.gcf()

        try:
            mlflow.log_figure(
                fig,
                f"shap/{name}.png",
                save_kwargs={"bbox_inches": "tight"}
            )
        finally:
            plt.close(fig)


def log_dl_learning_curves(
    history: dict[str, list[float]],
    best_epoch: int
) -> None:
    """Сохраняет историю обучения, кривые ошибок и learning rate"""

    # Столбец epoch совпадает с шагом в MLflow. После ранней остановки длина
    # истории меньше лимита epochs, поэтому используем фактическое число строк
    history_df = pd.DataFrame(history)

    history_df.insert(
        0, "epoch", range(1, len(history_df) + 1)
    )

    mlflow.log_text(
        history_df.to_csv(index=False),
        "evaluation/training_history.csv"
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        history_df["epoch"],
        history_df["train_loss"],
        label="Train MSE",
        color="royalblue"
    )

    ax.plot(
        history_df["epoch"],
        history_df["val_loss"],
        label="Validation MSE",
        color="tomato"
    )

    ax.axvline(
        best_epoch,
        color="green",
        linestyle="--",
        label=f"Best epoch: {best_epoch}"
    )

    ax.set_title("MLP Learning Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    mlflow.log_figure(
        fig,
        "evaluation/learning_curve.png"
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.step(
        history_df["epoch"],
        history_df["lr"],
        where="post",
        color="purple"
    )

    ax.set_title("Learning Rate Schedule")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    mlflow.log_figure(
        fig,
        "evaluation/learning_rate.png"
    )

    plt.close(fig)
