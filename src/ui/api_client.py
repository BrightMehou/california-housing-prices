"""Client HTTP indépendant de l'interface pour communiquer avec l'API."""

import os
from typing import Any

import requests


class ApiClientError(Exception):
    """Erreur de communication ou de réponse provenant de l'API."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class ApiClient:
    """Client HTTP pour l'API de prédiction et de monitoring."""

    def __init__(self, base_url: str | None = None) -> None:
        configured_url = (
            base_url
            if base_url is not None
            else os.getenv("API_BASE_URL", "http://localhost:8000")
        )
        self.base_url = configured_url.rstrip("/")

    def build_url(self, path: str) -> str:
        """Construit une URL d'API en normalisant les séparateurs."""
        return f"{self.base_url}/{path.lstrip('/')}"

    def fetch_json(self, path: str) -> Any:
        """Récupère un endpoint JSON de l'API et retourne la réponse décodée."""
        url = self.build_url(path)
        try:
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            return response.json()
        except requests.HTTPError as error:
            status_code = error.response.status_code if error.response else None
            raise ApiClientError("La requête à l'API a échoué.", status_code) from error
        except requests.RequestException as error:
            raise ApiClientError("La requête à l'API a échoué.") from error

    def predict(self, input_data: dict[str, float]) -> Any:
        """Envoie les caractéristiques à l'API et retourne sa réponse JSON."""
        try:
            response = requests.post(
                self.build_url("/predict"),
                json=input_data,
                timeout=30,
            )
            if response.status_code != 200:
                raise requests.HTTPError(response=response)
            return response.json()
        except requests.HTTPError as error:
            status_code = error.response.status_code if error.response else None
            raise ApiClientError(
                "La requête au modèle a échoué.", status_code
            ) from error
        except requests.RequestException as error:
            raise ApiClientError("La requête au modèle a échoué.") from error


api_client = ApiClient()
