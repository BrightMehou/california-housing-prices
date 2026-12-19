import pytest
import requests

from src.ui.api_client import ApiClient, ApiClientError


class MockResponse:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self.payload = payload

    def json(self) -> dict:
        return self.payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


@pytest.fixture
def api_client() -> ApiClient:
    return ApiClient("http://example.test")


def test_predict_returns_api_payload(monkeypatch, api_client: ApiClient) -> None:
    payload = {"prediction": [3.0], "shap_values": [[0.1]]}
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: MockResponse(200, payload),
    )

    assert api_client.predict({"MedInc": 5.0}) == payload


def test_predict_wraps_non_success_status(monkeypatch, api_client: ApiClient) -> None:
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: MockResponse(500, {}),
    )

    with pytest.raises(ApiClientError) as error:
        api_client.predict({"MedInc": 5.0})

    assert error.value.status_code == 500


def test_predict_wraps_request_errors(monkeypatch, api_client: ApiClient) -> None:
    def raise_connection_error(*args, **kwargs):
        raise requests.ConnectionError("unavailable")

    monkeypatch.setattr(requests, "post", raise_connection_error)

    with pytest.raises(ApiClientError) as error:
        api_client.predict({"MedInc": 5.0})

    assert error.value.status_code is None


def test_fetch_json_wraps_http_errors(monkeypatch, api_client: ApiClient) -> None:
    monkeypatch.setattr(
        requests,
        "get",
        lambda *args, **kwargs: MockResponse(503, {}),
    )

    with pytest.raises(ApiClientError) as error:
        api_client.fetch_json("/drift")

    assert error.value.status_code == 503
