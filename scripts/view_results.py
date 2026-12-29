"""Запускает MLflow с временной копией опубликованного эксперимента."""

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    """Изолирует правки через интерфейс от снимка и локальной базы обучения."""
    snapshot = Path(__file__).resolve().parents[1] / "experiments"
    with TemporaryDirectory(prefix="boston-mlflow-") as directory:
        work = Path(directory)
        shutil.copy2(snapshot / "mlflow.db", work / "mlflow.db")
        shutil.copytree(snapshot / "mlartifacts", work / "mlartifacts")

        # В контейнере слушаем внутренний интерфейс. Compose публикует порт
        # только на 127.0.0.1 хоста. При обычном запуске используем loopback.
        host = "0.0.0.0" if sys.argv[1:] == ["--docker"] else "127.0.0.1"
        command = [
            sys.executable, "-m", "mlflow", "server",
            "--host", host, "--port", "5002", "--workers", "1",
            "--backend-store-uri", "sqlite:///mlflow.db",
            "--artifacts-destination", "./mlartifacts",
        ]
        try:
            subprocess.run(command, cwd=work, check=True)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
