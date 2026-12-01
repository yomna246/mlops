"""Tests unitaires de model_pipeline.py."""

import pandas as pd
import pytest

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


@pytest.fixture
def sample_csv(tmp_path):
    """Crée un petit CSV factice au même format que Churn_Modelling.csv."""
    n = 100
    df = pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": range(1000, 1000 + n),
            "Surname": ["Test"] * n,
            "CreditScore": [500 + 3 * i for i in range(n)],
            "Geography": ["France", "Spain"] * (n // 2),
            "Gender": ["Male", "Female"] * (n // 2),
            "Age": [25 + i % 40 for i in range(n)],
            "Tenure": [i % 10 for i in range(n)],
            "Balance": [1000.0 * (i % 7) for i in range(n)],
            "NumOfProducts": [1 + i % 3 for i in range(n)],
            "HasCrCard": [i % 2 for i in range(n)],
            "IsActiveMember": [(i // 2) % 2 for i in range(n)],
            "EstimatedSalary": [30000.0 + 500 * i for i in range(n)],
            "Exited": [0, 1] * (n // 2),
        }
    )
    path = tmp_path / "churn_test.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_prepare_data_shapes_and_columns(sample_csv):
    """prepare_data découpe 75/25 et retire les colonnes inutiles."""
    x_train, x_test, y_train, y_test = prepare_data(sample_csv, test_size=0.25)
    assert len(x_train) == 75 and len(x_test) == 25
    assert len(y_train) == 75 and len(y_test) == 25
    for col in ["Surname", "Geography", "RowNumber", "CustomerId", "Exited"]:
        assert col not in x_train.columns
    assert set(x_train["Gender"].unique()) <= {0, 1}


def test_train_save_load_evaluate(sample_csv, tmp_path):
    """Le cycle entraîner, sauvegarder, charger, évaluer fonctionne."""
    x_train, x_test, y_train, y_test = prepare_data(sample_csv)
    model = train_model(x_train, y_train, n_estimators=10)
    model_file = tmp_path / "model.joblib"
    save_model(model, str(model_file))
    assert model_file.exists()
    loaded = load_model(str(model_file))
    accuracy, matrix, _ = evaluate_model(loaded, x_test, y_test)
    assert 0.0 <= accuracy <= 1.0
    assert matrix.shape[0] == matrix.shape[1]
