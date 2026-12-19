"""Fonctions d'interface partagées entre l'application et ses pages."""

import json
import logging
from typing import Any

import pandas as pd
import streamlit as st

from src.ui.api_client import (
    ApiClientError,
    api_client,
)

logger = logging.getLogger(__name__)


def model_prediction(
    input_data: dict[str, float],
) -> tuple[str, list[Any] | None]:
    """Appelle le client et prépare les messages à afficher dans l'interface."""
    logger.info("Envoi des données au modèle : %s", input_data)
    try:
        result = api_client.predict(input_data)
    except ApiClientError as error:
        logger.exception("Erreur de prédiction")
        if error.status_code is not None:
            return "⚠️ Erreur : le modèle a retourné une réponse incorrecte.", None
        return "❌ Erreur : impossible de contacter le modèle.", None

    prediction = result["prediction"][0]
    shap_values = result.get("shap_values", [[]])[0]
    logger.info("Réponse reçue du modèle : %f avec SHAP %s", prediction, shap_values)

    text_output = (
        f"💰 Le prix prédit pour le logement est : **{prediction * (10**5):,.0f} $**."
    )
    return text_output, shap_values


def load_monitoring_data() -> dict[str, Any]:
    """Charge les données API et signale les erreurs dans l'interface."""
    try:
        predictions = api_client.fetch_json("/predictions") or []
    except ApiClientError:
        url = api_client.build_url("/predictions")
        logger.exception("Erreur API: %s", url)
        st.error(f"❌ Impossible de joindre l'API : {url}")
        predictions = []

    try:
        drift_report = api_client.fetch_json("/drift")
    except ApiClientError:
        url = api_client.build_url("/drift")
        logger.exception("Erreur API: %s", url)
        st.error(f"❌ Impossible de joindre l'API : {url}")
        drift_report = None

    return {"predictions": predictions, "drift_report": drift_report}


def serialize_metric_value(value: Any) -> str:
    """Convertit les valeurs de métrique en texte lisible et Arrow-compatible."""
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    if value is None:
        return "null"
    return str(value)


def build_metrics_dataframe(metrics: list[dict[str, Any]]) -> pd.DataFrame:
    """Construit un DataFrame exploitable pour l'affichage des métriques de drift."""
    normalized_metrics = [
        {
            "metric_name": metric.get("metric_name", ""),
            "value": serialize_metric_value(metric.get("value")),
        }
        for metric in metrics
    ]
    return pd.DataFrame(normalized_metrics)
