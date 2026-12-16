"""Offline checks of full-results detection from a scenario's blobs."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nhpy.config import EmptyContainerError

# The module loads environment configuration on import.
with patch("nhpy.utils._load_dotenv_file"):
    from nhpy import check_full_results


@pytest.mark.parametrize(
    "blob_names, expected",
    [
        (["params.json", "ip/model_run=1/0.parquet"], True),
        (["default.parquet"], False),
        (["ip/0.parquet"], False),
        (["ip/model_run=1/1.parquet"], False),
        ([], False),
    ],
    ids=["full-results", "flat", "no-model-run", "no-first-partition", "empty"],
)
def test_check_full_results_uses_blob_layout(monkeypatch, blob_names, expected):
    account_url = "https://example.invalid"
    container_name = "synthetic"
    scenario = "v6.0/RXX/scenario-a/20261013_100000"
    monkeypatch.setattr(
        check_full_results, "get_azure_credentials", lambda: (account_url, container_name)
    )
    load_params = Mock(
        return_value={
            "app_version": "v6.0",
            "dataset": "RXX",
            "scenario": "scenario-a",
            "create_datetime": "20261013_100000",
            "original_datetime": "20261013_100000",
        },
    )
    monkeypatch.setattr(check_full_results, "_load_scenario_params", load_params)
    list_blobs = Mock(return_value=[SimpleNamespace(name=name) for name in blob_names])
    if not blob_names:
        list_blobs.side_effect = EmptyContainerError(
            container_name, f"full-model-results/{scenario}"
        )
    monkeypatch.setattr(check_full_results, "get_azure_blobs", list_blobs)

    aggregated_path = f"aggregated-model-results/{scenario}"
    assert check_full_results.check_full_results(aggregated_path) is expected
    load_params.assert_called_once_with(
        results_path=aggregated_path,
        account_url=account_url,
        container_name=container_name,
    )
    list_blobs.assert_called_once_with(
        path=f"full-model-results/{scenario}",
        account_url=account_url,
        container_name=container_name,
    )
