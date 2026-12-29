"""Подбор гиперпараметров, оценка и сохранение регрессионных моделей"""

from collections.abc import Mapping
from contextlib import nullcontext
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any

import joblib
import mlflow
import optuna
import pandas as pd
from omegaconf import OmegaConf
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

from config import config
from mlflow_tracker import (
    log_cv_results,
    log_learning_curve,
    log_optuna_results,
    log_shap_results,
)
from preprocessing import data_split, get_features


def get_class(class_path: str) -> type[Any]:
    """Загружает класс модели или валидатора по полному пути из конфига"""
    # Делим по последней точке, сохраняя полный путь к вложенному модулю
    module_name, class_name = class_path.rsplit(".", 1)
    module = import_module(module_name)

    return getattr(module, class_name)


def get_fixed_params(model_class: type[BaseEstimator]) -> dict[str, Any]:
    """Отбирает общие параметры, которые модель объявляет через get_params"""
    supported_params = model_class().get_params(deep=False)

    fixed_params = {
        name: value
        for name, value in config.fixed_params.items()
        if name in supported_params
    }

    return fixed_params


def suggest_params(
    trial: optuna.trial.Trial,
    model_config: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Подбирает параметры модели или PCA для одного испытания Optuna"""
    params = {}

    for name, param in model_config.items():
        suggest = getattr(trial, f"suggest_{param['type']}")
        kwargs = {k: v for k, v in param.items() if k != "type"}

        params[name] = suggest(name, **kwargs)

    return params


def save_pipeline(pipeline: Pipeline) -> Path:
    """Сохраняет обученный пайплайн в Joblib и возвращает путь к файлу

    Если включены MLflow и log_to_mlflow, добавляет файл к текущему запуску
    """
    cfg = config.joblib

    save_dir = Path(cfg.path)
    save_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    filename = f"{cfg.name}_{timestamp}.joblib"

    model_path = save_dir / filename

    joblib.dump(
        pipeline,
        model_path,
        compress=cfg.compress
    )

    if config.mlflow.enabled and cfg.log_to_mlflow:
        mlflow.log_artifact(
            str(model_path),
            artifact_path="model"
        )

    print(f"Model saved to {model_path}")

    return model_path


def run_classic_ml() -> None:
    """Подбирает параметры на обучающей выборке и оценивает модель на тестовой

    Настройки MLflow и Joblib определяют, какие результаты и какую версию
    обученного пайплайна сохранить
    """
    if config.mlflow.enabled:
        mlflow.set_tracking_uri(config.mlflow.tracking_uri)
        mlflow.set_experiment(config.mlflow.experiment_name)

    df = pd.read_csv(config.data.path)
    X_train, X_test, y_train, y_test = data_split(df)
    _, ordinal_features, numerical_features = get_features(df)

    if config.scale:
        num_pipeline = Pipeline(steps=[
            ('scaler', StandardScaler() if config.scaling.standard_scaler else
                       MinMaxScaler() if config.scaling.min_max_scaler else
                       RobustScaler())
        ])
    if config.encode:
        cat_pipeline = Pipeline(steps=[
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False) if config.encoding.one_hot_encoding else
                        OrdinalEncoder() if config.encoding.ordinal_encoding else
                        TargetEncoder())
        ])

    model_config = config.models[config.model]
    model_class = get_class(model_config.class_path)
    fixed_params = get_fixed_params(model_class)
    # Специфичные настройки модели имеют приоритет над общими значениями
    fixed_params.update(model_config.get("fixed_params", {}))

    cv_class = get_class(config.validation.class_path)
    cv = cv_class(**config.validation.params)

    splits = list(cv.split(X_train, y_train))

    transformers = []

    if config.scale:
        transformers.append(
            ('num_pipeline', num_pipeline, numerical_features)
        )

    if config.encode:
        transformers.append(
            ('cat_pipeline', cat_pipeline, list(ordinal_features))
        )

    col_transformer = ColumnTransformer(
        transformers=transformers,
        remainder='passthrough'
    )

    def objective(trial: optuna.trial.Trial) -> float:
        """Возвращает средний балл валидации и записывает результаты каждого фолда"""
        params = suggest_params(
            trial,
            OmegaConf.to_container(model_config.params, resolve=True)
        )

        steps = [
            ('preprocessor', col_transformer)
        ]

        if config.pca.enabled:

            use_pca = trial.suggest_categorical(
                'use_pca', [True, False]
            )

            if use_pca:
                pca_params = suggest_params(
                    trial,
                    OmegaConf.to_container(config.pca.params, resolve=True)
                )

                steps.append(
                    ('pca', PCA(**pca_params, random_state=config.general.seed))
                )

        steps.append(
            ('model', model_class(**params, **fixed_params))
        )

        full_pipeline = Pipeline(steps=steps)

        scores = cross_validate(
            full_pipeline,
            X_train,
            y_train,
            cv=splits,
            scoring={
                "objective": config.validation.scoring,
                "mse": "neg_mean_squared_error"
            },
            return_train_score=True,
            error_score="raise"
        )

        trial.set_user_attr(
            "train_mse",
            (-scores["train_mse"]).tolist()
        )

        trial.set_user_attr(
            "val_mse",
            (-scores["test_mse"]).tolist()
        )

        trial.set_user_attr(
            "fit_time",
            scores["fit_time"].tolist()
        )

        trial.set_user_attr(
            "score_time",
            scores["score_time"].tolist()
        )

        return scores["test_objective"].mean()

    run = (
        mlflow.start_run(run_name=config.mlflow.run_name)
        if config.mlflow.enabled
        else nullcontext()
    )

    with run:

        if config.mlflow.enabled:
            mlflow.log_text(
                OmegaConf.to_yaml(config, resolve=True),
                "config/config.yaml"
            )

        study = optuna.create_study(
            direction=config.optuna.direction,
            sampler=optuna.samplers.TPESampler(seed=config.general.seed)
        )

        study.optimize(
            objective,
            n_trials=config.optuna.n_trials,
            show_progress_bar=config.optuna.show_progress_bar
        )

        if config.mlflow.enabled:
            log_optuna_results(study)
            log_cv_results(study)

        best_params = study.best_trial.params

        if config.mlflow.enabled:
            mlflow.log_params({
                "model": config.model,
                "seed": config.general.seed,
                "scale": config.scale,
                "encode": config.encode,
                "validation": config.validation.class_path,
                "scoring": config.validation.scoring,
                "n_trials": config.optuna.n_trials,
                "test_size": config.data.test_size,

                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "n_features": X_train.shape[1],
                "best_trial": study.best_trial.number,

                **{
                    f"cv_{k}": v
                    for k, v in config.validation.params.items()
                },

                **fixed_params,
                **best_params
            })

        # Optuna хранит параметры PCA и регрессора в одном словаре
        model_params = {
            k: v for k, v in best_params.items()
            if k in model_config.params
        }

        pca_params = {
            k: v for k, v in best_params.items()
            if k in config.pca.params
        }

        steps = [
            ('preprocessor', col_transformer)
        ]

        if best_params.get('use_pca', False):
            steps.append(
                ('pca', PCA(**pca_params, random_state=config.general.seed))
            )

        steps.append(
            ('model', model_class(**model_params, **fixed_params))
        )

        best_pipeline = Pipeline(steps=steps)

        if config.mlflow.enabled and config.learning_curve.enabled:
            log_learning_curve(
                best_pipeline,
                X_train,
                y_train,
                splits
            )

        best_pipeline.fit(X_train, y_train)

        y_pred = best_pipeline.predict(X_test)

        # Имена совпадают с DL для сравнения в MLflow. MAPE в процентах.
        metrics = {
            "test_mae": mean_absolute_error(y_test, y_pred),
            "test_mse": mean_squared_error(y_test, y_pred),
            "test_rmse": root_mean_squared_error(y_test, y_pred),
            "test_mape": mean_absolute_percentage_error(y_test, y_pred) * 100,
            "test_medae": median_absolute_error(y_test, y_pred),
            "test_r2": r2_score(y_test, y_pred)
        }

        if config.mlflow.enabled:
            mlflow.log_metrics(metrics)

            if config.shap.enabled:
                log_shap_results(
                    best_pipeline,
                    X_train,
                    X_test
                )

        if config.joblib.enabled:

            if config.joblib.refit_on_full_data:

                X = df.drop(columns=[config.data.target_column])
                y = df[config.data.target_column]

                final_pipeline = clone(best_pipeline)

                final_pipeline.fit(X, y)

            else:
                final_pipeline = best_pipeline

            save_pipeline(final_pipeline)
