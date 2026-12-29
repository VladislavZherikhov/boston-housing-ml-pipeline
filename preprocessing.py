"""Разделение строк и определение групп признаков классического пайплайна."""

import pandas as pd
from omegaconf import ListConfig
from sklearn.model_selection import train_test_split

from config import config


def data_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Отделяет тестовую выборку и возвращает X_train, X_test, y_train, y_test."""
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop(columns=config.data.target_column),
        df[config.data.target_column],
        test_size=config.data.test_size,
        random_state=config.general.seed
    )
    return X_train, X_test, y_train, y_test


def get_features(df: pd.DataFrame) -> tuple[ListConfig, ListConfig, list[str]]:
    """Возвращает бинарные, порядковые и числовые признаки."""
    binary_features = config.data.binary_features
    ordinal_features = config.data.ordinal_features
    numerical_features = df.drop(
        columns=binary_features + ordinal_features + [config.data.target_column]
    ).columns.tolist()

    return binary_features, ordinal_features, numerical_features
