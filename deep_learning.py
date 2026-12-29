"""Обучение MLP на фиксированном разбиении, выбор весов и оценка на тесте"""

import random
from contextlib import nullcontext
from copy import deepcopy

import mlflow
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from config import config
from mlflow_tracker import log_dl_learning_curves, log_dl_shap_results


class MLP(nn.Module):
    """Регрессор с двумя скрытыми слоями и одним прогнозом для каждой строки"""

    def __init__(self, input_dim: int) -> None:
        """Принимает число столбцов после предобработки, без целевой переменной"""
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Преобразует батч формы (N, input_dim) в столбец прогнозов (N, 1)"""
        return self.network(x)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Обновляет веса после каждого батча и возвращает среднюю ошибку за эпоху"""
    model.train()

    total_loss = 0.0
    total_samples = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        predictions = model(X_batch)

        loss = criterion(predictions, y_batch)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)
        total_samples += X_batch.size(0)

    return total_loss / total_samples


@torch.no_grad()
def validate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> float:
    """Измеряет MSE на валидации для scheduler и выбора лучшей эпохи"""
    model.eval()

    total_loss = 0.0
    total_samples = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        predictions = model(X_batch)

        loss = criterion(predictions, y_batch)

        total_loss += loss.item() * X_batch.size(0)
        total_samples += X_batch.size(0)

    return total_loss / total_samples


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает ответы и прогнозы в одном порядке для расчёта метрик sklearn"""
    model.eval()

    predictions = []
    targets = []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)

        y_pred = model(X_batch)

        predictions.append(y_pred.cpu())
        targets.append(y_batch.cpu())

    y_pred = torch.cat(predictions).numpy().ravel()
    y_true = torch.cat(targets).numpy().ravel()

    return y_true, y_pred


def train_deep_learning() -> None:
    """Выбирает веса по validation MSE и оценивает их на отложенном тесте

    MLflow запускается во внешней функции. Все метрики, кривые и объяснения
    относятся к одному запуску, даже если обучение остановлено досрочно
    """
    df = pd.read_csv(config.data.path)
    X = df.drop(columns=config.data.target_column)
    y = df[config.data.target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=config.general.seed
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.15 / 0.85,
        random_state=config.general.seed
    )

    binary_features = ["chas"]
    ordinal_features = ["rad"]

    num_cols = X.columns.drop(binary_features + ordinal_features).tolist()

    # chas остаётся бинарным. Флаг config.scale относится только к classic_ml
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols + ordinal_features)
        ],
        remainder="passthrough"
    )

    X_train_scaled = preprocessor.fit_transform(X_train)
    X_val_scaled = preprocessor.transform(X_val)
    X_test_scaled = preprocessor.transform(X_test)

    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)

    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).reshape(-1, 1)
    y_val_tensor = torch.tensor(y_val.values, dtype=torch.float32).reshape(-1, 1)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).reshape(-1, 1)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.deep_learning.batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.deep_learning.batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.deep_learning.batch_size,
        shuffle=False
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    random.seed(config.general.seed)
    np.random.seed(config.general.seed)
    torch.manual_seed(config.general.seed)

    input_dim = X_train_tensor.shape[1]
    model = MLP(input_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )

    if config.mlflow.enabled:
        mlflow.log_params({
            "model": model.__class__.__name__,
            "seed": config.general.seed,
            "device": str(device),

            "input_dim": input_dim,
            "hidden_dims": "64, 32",
            "activation": "ReLU",
            "normalization": "BatchNorm1d",
            "dropout": 0.1,

            "trainable_params": sum(
                p.numel()
                for p in model.parameters()
                if p.requires_grad
            ),

            "optimizer": optimizer.__class__.__name__,
            "loss_function": criterion.__class__.__name__,
            "scheduler": scheduler.__class__.__name__,

            "initial_lr": optimizer.param_groups[0]["lr"],
            "weight_decay": optimizer.param_groups[0]["weight_decay"],
            "scheduler_factor": scheduler.factor,
            "scheduler_patience": scheduler.patience,
            "min_lr": scheduler.min_lrs[0],

            "batch_size": config.deep_learning.batch_size,
            "max_epochs": config.deep_learning.epochs,
            "early_stopping_patience": config.deep_learning.patience,

            "scale": True,
            "scaler": "StandardScaler",
            "encode": False,

            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "test_samples": len(test_dataset),
            "n_features": input_dim
        })

        mlflow.log_text(
            str(model),
            "model/architecture.txt"
        )

    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = None

    epochs_without_improvement = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "lr": []
    }

    progress_bar = tqdm(range(1, config.deep_learning.epochs + 1))

    for epoch in progress_bar:

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss = validate(
            model, val_loader, criterion, device
        )

        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)

        if config.mlflow.enabled:
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "learning_rate": current_lr
                },
                step=epoch
            )

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        progress_bar.set_postfix(
            train_loss=f"{train_loss:.4f}",
            val_loss=f"{val_loss:.4f}",
            best_loss=f"{best_val_loss:.4f}",
            lr=f"{current_lr:.2e}",
            patience=epochs_without_improvement
        )

        if epochs_without_improvement >= config.deep_learning.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_weights)
    model.eval()

    y_true, y_pred = predict(model, test_loader, device)

    # Имена и единицы совпадают с classic_ml.py. MAPE перевел из доли в проценты
    metrics = {
        "test_mae": mean_absolute_error(y_true, y_pred),
        "test_mse": mean_squared_error(y_true, y_pred),
        "test_rmse": root_mean_squared_error(y_true, y_pred),
        "test_mape": mean_absolute_percentage_error(y_true, y_pred) * 100,
        "test_medae": median_absolute_error(y_true, y_pred),
        "test_r2": r2_score(y_true, y_pred)
    }

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    if config.mlflow.enabled:
        mlflow.log_metrics(metrics)

        mlflow.log_metrics({
            "best_epoch": best_epoch,
            "total_epochs": len(history["train_loss"]),
            "best_val_mse": best_val_loss,
            "best_val_rmse": np.sqrt(best_val_loss),
            "final_lr": history["lr"][-1]
        })

        mlflow.set_tag(
            "early_stopping",
            str(
                epochs_without_improvement
                >= config.deep_learning.patience
            )
        )

        if config.learning_curve.enabled:
            log_dl_learning_curves(history, best_epoch)

        if config.shap.enabled:
            log_dl_shap_results(model, X_train_tensor, X_test_tensor, preprocessor)


def run_deep_learning() -> None:
    """Запускает обучение нейросети и управляет экспериментом MLflow"""

    if config.mlflow.enabled:
        mlflow.set_tracking_uri(config.mlflow.tracking_uri)
        mlflow.set_experiment(config.mlflow.experiment_name)

    # Контекст завершает запуск и при исключении. При отключённом MLflow
    # nullcontext позволяет использовать тот же цикл обучения без записи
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

        train_deep_learning()
