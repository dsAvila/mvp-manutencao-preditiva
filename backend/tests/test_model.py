from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

pytestmark = pytest.mark.filterwarnings(
    f"ignore::{InconsistentVersionWarning.__module__}.{InconsistentVersionWarning.__name__}"
)

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "model" / "modelo_final.joblib"
X_TEST_PATH = BASE_DIR / "model" / "X_test.csv"
Y_TEST_PATH = BASE_DIR / "model" / "y_test.csv"

# Thresholds mínimos estabelecidos para implantação (Quality Gate)
MIN_ACCURACY = 0.95
MIN_F1_SCORE = 0.60
MIN_ROC_AUC = 0.90


@pytest.fixture(scope="module")
def artefatos():
    """Carrega o modelo treinado e o conjunto de teste holdout."""
    modelo = joblib.load(MODEL_PATH)
    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).squeeze("columns")
    return modelo, X_test, y_test


def test_artefatos_existem():
    """Garante que o modelo serializado e os dados de teste estão presentes."""
    assert MODEL_PATH.exists(), f"Modelo não encontrado em {MODEL_PATH}"
    assert X_TEST_PATH.exists(), f"X_test não encontrado em {X_TEST_PATH}"
    assert Y_TEST_PATH.exists(), f"y_test não encontrado em {Y_TEST_PATH}"


def test_desempenho_metricas_modelo(artefatos):
    """Assegura que o modelo atende aos requisitos mínimos de desempenho."""
    modelo, X_test, y_test = artefatos

    y_pred = modelo.predict(X_test)
    y_prob = modelo.predict_proba(X_test)[:, 1]

    acuracia = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    assert acuracia >= MIN_ACCURACY, (
        f"Acurácia abaixo do limite: {acuracia:.4f} < {MIN_ACCURACY}"
    )
    assert f1 >= MIN_F1_SCORE, (
        f"F1-Score abaixo do limite: {f1:.4f} < {MIN_F1_SCORE}"
    )
    assert roc_auc >= MIN_ROC_AUC, (
        f"ROC-AUC abaixo do limite: {roc_auc:.4f} < {MIN_ROC_AUC}"
    )


def test_contrato_saida_predicao(artefatos):
    """Valida formato, classes binárias e intervalo de probabilidades."""
    modelo, X_test, _ = artefatos
    amostra = X_test.head(10)

    predicoes = modelo.predict(amostra)
    probabilidades = modelo.predict_proba(amostra)

    assert predicoes.shape == (10,)
    assert set(np.unique(predicoes)).issubset({0, 1})
    assert probabilidades.shape == (10, 2)
    assert np.all((probabilidades >= 0.0) & (probabilidades <= 1.0))