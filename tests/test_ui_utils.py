import pandas as pd

from src.ui.api_client import ApiClient
from src.ui.ui_utils import build_metrics_dataframe


def test_build_url_normalizes_slashes() -> None:
    client = ApiClient("http://example.test/")

    assert client.build_url("/predict") == "http://example.test/predict"


def test_build_metrics_dataframe_serializes_values() -> None:
    metrics = [
        {"metric_name": "nested", "value": {"b": 2, "a": 1}},
        {"metric_name": "empty", "value": None},
    ]

    result = build_metrics_dataframe(metrics)

    expected = pd.DataFrame(
        [
            {"metric_name": "nested", "value": '{"a": 1, "b": 2}'},
            {"metric_name": "empty", "value": "null"},
        ],
    )
    pd.testing.assert_frame_equal(result, expected)
