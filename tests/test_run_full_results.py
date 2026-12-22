"""Offline checks for copying saved scenario parameters into a full-results run."""

from unittest.mock import Mock

import pytest

from nhpy import run_full_results, utils

SCENARIO_PATH = "aggregated-model-results/v6.0/RXX/example/20261013_100000/"


@pytest.fixture
def saved_params(monkeypatch):
    params = {
        "app_version": "v6.0",
        "dataset": "RXX",
        "scenario": "example",
        "create_datetime": "20261013_100000",
        "user": "original",
        "viewable": True,
        "model_runs": 2,
        "extra": {"values": [0.5, None, False]},
    }
    monkeypatch.setattr(utils, "connect_to_container", Mock())
    monkeypatch.setattr(utils, "load_agg_params", Mock(return_value=params))
    return params


@pytest.mark.parametrize("has_create_datetime", [True, False])
def test_full_results_preserves_model_parameters(
    monkeypatch, saved_params, has_create_datetime
):
    if not has_create_datetime:
        del saved_params["create_datetime"]
    expected = {
        **saved_params,
        "original_datetime": "20261013_100000",
        "user": "ds-team",
        "viewable": False,
    }
    validate = Mock()
    monkeypatch.setattr(run_full_results, "validate_params", validate)

    def submit(params, version, *, save_full_model_results):
        validate.assert_called_once_with(expected, "v6.0")
        assert params == expected
        assert version == "v6.0"
        assert save_full_model_results is True
        return {
            "dataset": "RXX",
            "create_datetime": "20261013_110000",
            "model_run_id": "copy-id",
        }

    monkeypatch.setattr(run_full_results, "create_model_run", submit)
    monkeypatch.setattr(run_full_results, "_track_container_status", Mock())

    paths = run_full_results.run_scenario_with_full_results(
        SCENARIO_PATH, "https://example.invalid", "synthetic"
    )

    assert saved_params["user"] == "original"
    assert saved_params["viewable"] is True
    assert saved_params.get("create_datetime") == expected.get("create_datetime")
    copy_path = "v6.0/RXX/example/20261013_110000"
    assert paths == {
        "aggregated_results_path": f"aggregated-model-results/{copy_path}",
        "full_results_path": f"full-model-results/{copy_path}",
        "original_datetime": "20261013_100000",
        "model_run_id": "copy-id",
    }


def test_start_container_isolates_client_mutation(monkeypatch, saved_params):
    params = run_full_results._prepare_full_results_params(
        {**saved_params, "original_datetime": "20261013_100000"}
    )
    original = params.copy()

    def submit(submitted, version, *, save_full_model_results):
        submitted["create_datetime"] = "20261013_110000"
        return {
            "create_datetime": submitted["create_datetime"],
            "model_run_id": "copy-id",
        }

    monkeypatch.setattr(run_full_results, "create_model_run", submit)

    metadata = run_full_results._start_container(params)

    assert metadata["create_datetime"] == "20261013_110000"
    assert params == original


def test_construct_results_path_requires_create_datetime(saved_params):
    del saved_params["create_datetime"]
    saved_params["original_datetime"] = "20261013_100000"
    with pytest.raises(ValueError, match="create_datetime"):
        utils._construct_results_path(saved_params)


@pytest.mark.parametrize(
    "field, value",
    [("app_version", 6), ("create_datetime", None), ("create_datetime", " ")],
)
def test_invalid_field_stops_before_schema_lookup(
    monkeypatch, saved_params, field, value
):
    saved_params[field] = value
    validate = Mock()
    monkeypatch.setattr(run_full_results, "validate_params", validate)
    submit = Mock()
    monkeypatch.setattr(run_full_results, "create_model_run", submit)

    with pytest.raises(ValueError, match=field):
        run_full_results.run_scenario_with_full_results(
            SCENARIO_PATH, "https://example.invalid", "synthetic"
        )

    validate.assert_not_called()
    submit.assert_not_called()
