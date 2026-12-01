"""Pipeline Prefect : orchestration des étapes du projet ML (churn)."""

import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

PYTHON_BIN = sys.executable  # python du venv actif
MAIN_PY = Path("main.py")
MODEL_PATH = Path("classifier.joblib")
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]


def _run(cmd):
    """Exécute une commande, affiche sa sortie et lève une erreur en cas d'échec."""
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"Échec de la commande : {' '.join(cmd)}")


# ----------------------------- TASKS -----------------------------
@task(name="install-dependencies")
def install_dependencies() -> None:
    logger = get_run_logger()
    _run([PYTHON_BIN, "-m", "pip", "install", "-r", "requirements.txt"])
    logger.info("Dependencies installed.")


@task(name="format-code")
def format_code() -> None:
    logger = get_run_logger()
    _run([PYTHON_BIN, "-m", "black", *CODE_FILES])
    logger.info("Code formatted with black.")


@task(name="lint-code")
def lint_code() -> None:
    logger = get_run_logger()
    _run([PYTHON_BIN, "-m", "flake8", "--max-line-length=88", *CODE_FILES])
    logger.info("Code quality OK (flake8).")


@task(name="security-check")
def security_check() -> None:
    logger = get_run_logger()
    _run([PYTHON_BIN, "-m", "bandit", "-ll", "-q", *CODE_FILES])
    logger.info("Security check OK (bandit).")


@task(name="unit-tests")
def unit_tests() -> None:
    logger = get_run_logger()
    _run([PYTHON_BIN, "-m", "pytest", "-q", "test_model_pipeline.py"])
    logger.info("Unit tests passed (pytest).")


@task(name="prepare-data")
def prepare_data() -> None:
    logger = get_run_logger()
    _run([PYTHON_BIN, str(MAIN_PY), "--prepare"])
    logger.info("Data preparation complete.")


@task(name="train-model")
def train_model() -> None:
    logger = get_run_logger()
    _run([PYTHON_BIN, str(MAIN_PY), "--train"])
    logger.info("Model training complete.")


@task(name="save-model")
def save_model() -> None:
    logger = get_run_logger()
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} introuvable : l'entraînement n'a rien sauvegardé"
        )
    logger.info(f"Model saved: {MODEL_PATH} ({MODEL_PATH.stat().st_size // 1024} Ko)")


@task(name="load-model")
def load_model() -> None:
    logger = get_run_logger()
    _run([PYTHON_BIN, str(MAIN_PY), "--load"])
    logger.info("Model loaded successfully.")


@task(name="evaluate-model")
def evaluate_model() -> None:
    logger = get_run_logger()
    _run([PYTHON_BIN, str(MAIN_PY), "--evaluate"])
    logger.info("Model evaluation complete.")


@task(name="start-api")
def start_api() -> None:
    logger = get_run_logger()
    logger.info("Starting FastAPI server...")

    subprocess.run(
        [
            PYTHON_BIN,
            "-m",
            "uvicorn",
            "app:app",
            "--reload",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ],
        check=True,
    )



# ----------------------------- FLOWS -----------------------------
@flow(name="install", log_prints=True)
def flow_install() -> None:
    install_dependencies()


@flow(name="train", log_prints=True)
def flow_train() -> None:
    prepare_data()
    train_model()


@flow(name="evaluate", log_prints=True)
def flow_evaluate() -> None:
    load_model()
    evaluate_model()


@flow(name="code", log_prints=True)
def flow_code() -> None:
    format_code()
    lint_code()
    security_check()
    unit_tests()


@flow(name="all", log_prints=True)
def flow_all() -> None:
    format_code()
    lint_code()
    security_check()
    unit_tests()
    prepare_data()
    train_model()
    save_model()
    evaluate_model()

@flow(name="api", log_prints=True)
def flow_api() -> None:
    load_model()
    start_api()

FLOWS = {
    "install": flow_install,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "code": flow_code,
    "all": flow_all,
    "api": flow_api,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument(
        "--flow", choices=FLOWS.keys(), default="all", help="Flow à lancer"
    )
    args = parser.parse_args()
    FLOWS[args.flow]()
