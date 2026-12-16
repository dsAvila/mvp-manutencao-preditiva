from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

# Caminhos absolutos relativos ao arquivo atual
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "modelo_final.joblib"

# Mapeamento entre chaves JSON da API e colunas exatas esperadas pelo pipeline
INPUT_FIELD_MAP: Dict[str, str] = {
    "air_temperature": "Air temperature [K]",
    "process_temperature": "Process temperature [K]",
    "rotational_speed": "Rotational speed [rpm]",
    "torque": "Torque [Nm]",
    "tool_wear": "Tool wear [min]",
}

# Limites físicos plausíveis para validação de segurança dos inputs
FIELD_BOUNDS: Dict[str, Tuple[float, float]] = {
    "air_temperature": (250.0, 400.0),
    "process_temperature": (250.0, 450.0),
    "rotational_speed": (0.0, 10000.0),
    "torque": (0.0, 200.0),
    "tool_wear": (0.0, 1000.0),
}

app = Flask(__name__)
CORS(app)


def carregar_modelo(caminho: Path):
    """Carrega o pipeline treinado a partir do disco."""
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo do modelo não encontrado em: {caminho}")
    return joblib.load(caminho)


modelo = carregar_modelo(MODEL_PATH)


def validar_e_converter_entrada(payload: Any) -> pd.DataFrame:
    """Valida o JSON recebido e retorna um DataFrame de 1 linha pronto para predição."""
    if not isinstance(payload, dict):
        raise ValueError("O corpo da requisição deve ser um objeto JSON válido.")

    dados_ordenados: Dict[str, list] = {}

    for campo_api, coluna_modelo in INPUT_FIELD_MAP.items():
        if campo_api not in payload or payload[campo_api] is None:
            raise ValueError(f"Campo obrigatório ausente: '{campo_api}'.")

        valor_bruto = payload[campo_api]
        if isinstance(valor_bruto, bool):
            raise ValueError(f"Valor inválido para '{campo_api}': esperado número.")

        try:
            valor_numerico = float(valor_bruto)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"O campo '{campo_api}' deve ser numérico.") from exc

        if not np.isfinite(valor_numerico):
            raise ValueError(f"O campo '{campo_api}' contém valor não finito.")

        minimo, maximo = FIELD_BOUNDS[campo_api]
        if not (minimo <= valor_numerico <= maximo):
            raise ValueError(
                f"O campo '{campo_api}' deve estar entre {minimo} e {maximo}."
            )

        dados_ordenados[coluna_modelo] = [valor_numerico]

    return pd.DataFrame(dados_ordenados)


@app.get("/health")
def health_check():
    """Endpoint simples para verificar disponibilidade da API e do modelo."""
    return jsonify(
        {
            "status": "ok",
            "model_loaded": modelo is not None,
            "algorithm": type(modelo.named_steps["model"]).__name__,
        }
    ), 200


@app.post("/predict")
def predict():
    """Recebe os 5 parâmetros dos sensores e retorna a classificação de falha."""
    payload = request.get_json(silent=True)

    try:
        df_entrada = validar_e_converter_entrada(payload)
    except ValueError as erro:
        return jsonify({"error": str(erro)}), 400

    classe_predita = int(modelo.predict(df_entrada)[0])
    probabilidades = modelo.predict_proba(df_entrada)[0]
    prob_falha = float(probabilidades[1])

    if prob_falha >= 0.50:
        nivel_risco = "Alto"
    elif prob_falha >= 0.20:
        nivel_risco = "Moderado"
    else:
        nivel_risco = "Baixo"

    return jsonify(
        {
            "prediction": classe_predita,
            "label": "Falha Detectada" if classe_predita == 1 else "Operação Normal",
            "probability": round(prob_falha, 4),
            "risk_level": nivel_risco,
            "model_info": {
                "algorithm": type(modelo.named_steps["model"]).__name__,
                "scaler": type(modelo.named_steps["scaler"]).__name__,
            },
        }
    ), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)