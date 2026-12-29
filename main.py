"""Точка входа для запуска одного эксперимента командой python main.py"""

from classic_ml import run_classic_ml
from config import config
from deep_learning import run_deep_learning


def main() -> None:
    """Запускает пайплайн, выбранный в конфиге"""

    # Каждая ветка сама открывает запуск MLflow и записывает параметры
    if config.general.field == "classic_ml":
        run_classic_ml()

    elif config.general.field == "dl":
        run_deep_learning()

    else:
        raise ValueError(f"Unknown field: {config.general.field}")


if __name__ == "__main__":
    main()
