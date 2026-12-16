"""Offline checks of completed-scenario comparisons."""

import runpy
import sys
from contextlib import nullcontext
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from azure.core.exceptions import AzureError

from nhpy.qa import scenarios

RESULTS_ROOT = "aggregated-model-results"
ACCOUNT_URL = "https://example.invalid"
CONTAINER = "synthetic"
REPORT_DATE = date(2026, 1, 3)
REPORT_FILENAMES = {
    f"QA_default_results_{REPORT_DATE}.csv",
    f"QA_stepcounts_{REPORT_DATE}.csv",
}


def results(kind="default"):
    frame = pd.DataFrame(
        {
            "dataset": "RXX",
            "sitetret": ["site_a"] * 3 + ["site_b"] * 3,
            "pod": "EL",
            "measure": "admissions",
            "model_run": [0, 1, 2] * 2,
            "value": [100.0, 90.0, 110.0, 200.0, 180.0, 220.0],
        }
    )
    if kind == "step_counts":
        return frame.loc[frame["model_run"] != 0].assign(
            activity_type="ip", change_factor="activity_avoidance", strategy="example"
        )
    return frame


def test_default_results_sum_sites_and_flag_baseline_only_changes():
    old = results().astype({"model_run": "Int64", "value": "Int64"})
    new = old.astype({"value": "Float64"})
    new.loc[new["model_run"] == 0, "value"] *= 0.9
    original = old.copy()
    report = scenarios.compare_result_frames(old, new, kind="default")
    assert report.index.tolist() == [("RXX", "EL", "admissions")]
    assert report.iloc[0].to_dict() == {
        "mean_old": 300,
        "mean_new": 300,
        "diff": 0,
        "%_diff": 0,
        "baseline_old": 300,
        "baseline_new": 270,
        "baseline_diff": -30,
        "baseline_%_diff": 10,
        "status": "review_required",
    }
    pd.testing.assert_frame_equal(old, original)


def test_step_counts_weight_raw_rows_and_accept_nullable_numbers():
    # Site B contributes twice as many rows, across two specialities.
    frame = results("step_counts").assign(specialty="first")
    extra = frame.loc[frame["sitetret"] == "site_b"].assign(
        specialty="second", value=lambda rows: rows["value"] + 100
    )
    old = pd.concat([frame, extra]).astype({"model_run": "Int64", "value": "Int64"})
    new = old.assign(value=old["value"].astype("Float64") * 0.8)
    report = scenarios.compare_result_frames(old, new, kind="step_counts")
    assert report.index.tolist() == [
        ("RXX", "ip", "EL", "activity_avoidance", "example", "admissions")
    ]
    assert report.iloc[0].to_dict() == {
        "mean_old": 200,
        "mean_new": 160,
        "diff": -40,
        "%_diff": 20,
        "status": "review_required",
    }


def test_missing_categories_and_zero_values_stay_distinct():
    zero = results("step_counts").assign(value=0.0, strategy=None)
    old = pd.concat([zero, zero.assign(pod="DC"), zero.assign(pod="OP")])
    new = pd.concat([zero, zero.assign(pod="NE"), zero.assign(pod="OP", value=5.0)])
    report = scenarios.compare_result_frames(old, new, kind="step_counts")
    rows = report.reset_index().set_index("pod")

    assert rows["status"].to_dict() == {
        "EL": "unchanged",
        "OP": "review_required",
        "DC": "missing_new",
        "NE": "missing_old",
    }
    assert rows["strategy"].isna().all()
    assert rows.loc["EL", "%_diff"] == 0
    assert rows.loc[["DC", "NE", "OP"], "%_diff"].isna().all()
    assert rows.loc["DC", "mean_old"] == rows.loc["NE", "mean_new"] == 0
    assert pd.isna(rows.loc["DC", "mean_new"]) and pd.isna(rows.loc["NE", "mean_old"])


def test_equal_means_with_different_run_counts_require_review():
    old = results("step_counts").assign(value=100.0)
    new = old.loc[old["model_run"] == 1]
    row = scenarios.compare_result_frames(old, new, kind="step_counts").iloc[0]
    assert row["diff"] == 0
    assert row["status"] == "review_required"


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda frame: frame.drop(columns="model_run"), "missing model_run"),
        (lambda frame: frame.drop(columns="measure"), "missing columns"),
        (lambda frame: frame.iloc[1:], "incomplete baseline"),
        (lambda frame: pd.concat([frame, frame.iloc[:1]]), "duplicate records"),
    ],
)
def test_invalid_result_layout_is_rejected(change, message):
    frame = results()
    with pytest.raises(ValueError, match=message):
        scenarios.compare_result_frames(change(frame), frame, kind="default")


@pytest.mark.parametrize(
    "column, value, message",
    [
        ("model_run", -1, "non-negative integers"),
        ("model_run", 1.5, "non-negative integers"),
        ("value", True, "real numeric"),
        ("value", pd.Series([pd.NA], dtype="Float64"), "missing or non-finite"),
        ("value", float("inf"), "non-finite"),
    ],
)
def test_invalid_result_values_are_rejected(column, value, message):
    frame = results()
    invalid = frame.assign(**{column: value})
    with pytest.raises(ValueError, match=message):
        scenarios.compare_result_frames(invalid, frame, kind="default")


@pytest.mark.parametrize(
    "kind, runs, message",
    [
        ("unknown", None, "Result kind"),
        ("step_counts", None, "baseline rows"),
        ("default", (0, 2), "positive integers"),
    ],
)
def test_result_kind_and_expected_runs_are_validated(kind, runs, message):
    frame = results()
    if kind == "step_counts":
        frame = frame.assign(activity_type="ip", change_factor="example", strategy=None)
    with pytest.raises(ValueError, match=message):
        scenarios.compare_result_frames(frame, frame, kind=kind, expected_runs=runs)


def result_path(version, dataset="RXX"):
    return f"{RESULTS_ROOT}/{version}/{dataset}/source/20260101_100000"


def selection(*datasets):
    return {
        dataset: {
            "results_path": result_path("v6.1", dataset) + "/",
            "new_results_path": result_path("dev", dataset) + "/",
        }
        for dataset in datasets
    }


@pytest.fixture
def saved_runs(monkeypatch):
    params, frames = {}, {}
    for dataset in ("RXX", "RYY"):
        for version in ("v6.1", "dev"):
            path = result_path(version, dataset)
            params[path] = {"dataset": dataset, "app_version": version, "model_runs": 2}
            frames[path] = {
                kind: results(kind).assign(dataset=dataset)
                for kind in ("default", "step_counts")
            }
    read_params = Mock(side_effect=lambda _client, path: params[path])
    read_results = Mock(
        side_effect=lambda _client, path, filename: frames[path][filename]
    )
    monkeypatch.setattr(scenarios.az, "load_agg_params", read_params)
    monkeypatch.setattr(scenarios.az, "load_agg_results", read_results)
    monkeypatch.setattr(scenarios, "date", SimpleNamespace(today=lambda: REPORT_DATE))
    monkeypatch.setattr("nhpy.run_full_results.create_model_run", unexpected_access)
    return SimpleNamespace(
        client=object(),
        params=params,
        frames=frames,
        read_params=read_params,
        read_results=read_results,
    )


def test_export_combines_providers_in_two_csvs_ranked_by_change(saved_runs, tmp_path):
    for dataset, scale in [("RXX", 0.95), ("RYY", 0.5)]:
        for frame in saved_runs.frames[result_path("dev", dataset)].values():
            frame.loc[frame["model_run"] > 0, "value"] *= scale
            frame.drop(columns="dataset", inplace=True)
    reports = scenarios.compare_scenarios(
        selection("RXX", "RYY"), tmp_path, container_client=saved_runs.client
    )
    assert {path.name for path in tmp_path.iterdir()} == REPORT_FILENAMES
    assert reports.keys() == {"default_results", "step_counts"}
    for filename in REPORT_FILENAMES:
        csv = pd.read_csv(tmp_path / filename)
        assert csv["dataset"].tolist() == ["RYY", "RXX"]
        assert csv["%_diff"].tolist() == pytest.approx([50, 5])


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"dataset": "RYY"}, "dataset/model version"),
        ({"app_version": "dev"}, "dataset/model version"),
        ({"model_runs": 0}, "positive integer"),
    ],
)
def test_saved_parameters_are_validated(saved_runs, tmp_path, overrides, message):
    saved_runs.params[result_path("v6.1")].update(overrides)
    with pytest.raises(ValueError, match=message):
        scenarios.compare_scenarios(
            selection("RXX"), tmp_path, container_client=saved_runs.client
        )
    saved_runs.read_results.assert_not_called()


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda frame: frame.loc[frame["model_run"] == 1], "model-run coverage"),
        (lambda frame: frame.assign(dataset="RYY"), "different or missing dataset"),
        (
            lambda frame: frame.assign(
                dataset=frame["dataset"]
                .astype("string")
                .mask(frame.index == frame.index[0])
            ),
            "missing dataset",
        ),
    ],
)
def test_invalid_second_product_leaves_no_csvs(saved_runs, tmp_path, change, message):
    comparison = saved_runs.frames[result_path("dev")]
    comparison["step_counts"] = change(comparison["step_counts"])
    with pytest.raises(ValueError, match=message):
        scenarios.compare_scenarios(
            selection("RXX"), tmp_path, container_client=saved_runs.client
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "paths, message",
    [
        ({}, "Select at least one"),
        (
            {
                "RXX": {
                    **selection("RXX")["RXX"],
                    "new_results_path": selection("RYY")["RYY"]["new_results_path"],
                }
            },
            "match the selected dataset",
        ),
        ({"RXX": {"results_path": None}}, "must be strings"),
    ],
)
def test_invalid_api_selection_stops_before_loading(saved_runs, tmp_path, paths, message):
    with pytest.raises(ValueError, match=message):
        scenarios.compare_scenarios(paths, tmp_path, container_client=saved_runs.client)
    saved_runs.read_params.assert_not_called()


@pytest.mark.parametrize("racing", [False, True], ids=["existing", "race"])
def test_export_keeps_existing_csv(saved_runs, monkeypatch, tmp_path, racing):
    target = tmp_path / f"QA_default_results_{REPORT_DATE}.csv"
    existing = "Existing report\n"
    if racing:
        to_csv = pd.DataFrame.to_csv

        def racing_writer(frame, path, **kwargs):
            if path == target:
                path.write_text(existing)
            return to_csv(frame, path, **kwargs)

        monkeypatch.setattr(pd.DataFrame, "to_csv", racing_writer)
    else:
        target.write_text(existing)

    with pytest.raises(FileExistsError):
        scenarios.compare_scenarios(
            selection("RXX"), tmp_path, container_client=saved_runs.client
        )
    assert target.read_text() == existing
    assert list(tmp_path.iterdir()) == [target]
    assert bool(saved_runs.read_params.call_count) == racing


def unexpected_access(*_args, **_kwargs):
    pytest.fail("Unexpected environment loading or model/storage access")


@pytest.fixture
def cli_args(monkeypatch, tmp_path):
    pair = selection("RXX")["RXX"]
    args = ["scenarios", *pair.values(), "--output-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(scenarios, "configure_logging", lambda: None)
    monkeypatch.setattr(scenarios, "_load_dotenv_file", unexpected_access)
    monkeypatch.setattr(scenarios.az, "connect_to_container", unexpected_access)
    monkeypatch.setattr("nhpy.run_full_results.create_model_run", unexpected_access)
    monkeypatch.delenv("AZ_STORAGE_EP", raising=False)
    monkeypatch.delenv("AZ_STORAGE_RESULTS", raising=False)
    return args, tmp_path


@pytest.mark.parametrize(
    "has_missing_category", [False, True], ids=["unchanged", "review"]
)
def test_cli_summarizes_rows_and_sets_exit_code(
    monkeypatch, cli_args, saved_runs, caplog, has_missing_category
):
    args, output = cli_args
    connect = Mock(return_value=nullcontext(saved_runs.client))
    monkeypatch.setattr(scenarios.az, "connect_to_container", connect)
    expected = [
        ("RXX", "default_results", "unchanged", "1"),
        ("RXX", "step_counts", "unchanged", "1"),
    ]
    if has_missing_category:
        monkeypatch.setenv("AZ_STORAGE_EP", "https://ignored.invalid")
        monkeypatch.setenv("AZ_STORAGE_RESULTS", "ignored")
        args.extend(["--account-url", ACCOUNT_URL, "--container", CONTAINER])
        reference = saved_runs.frames[result_path("v6.1")]
        frame = reference["step_counts"]
        reference["step_counts"] = pd.concat(
            [frame, frame.assign(pod="DC"), frame.assign(pod="OP")]
        )
        expected.append(("RXX", "step_counts", "missing_new", "2"))
    else:
        monkeypatch.setenv("AZ_STORAGE_EP", ACCOUNT_URL)
        monkeypatch.setenv("AZ_STORAGE_RESULTS", CONTAINER)

    with caplog.at_level("INFO", logger=scenarios.logger.name):
        assert scenarios.main() == int(has_missing_category)
    connect.assert_called_once_with(ACCOUNT_URL, CONTAINER)
    assert {path.name for path in output.iterdir()} == REPORT_FILENAMES
    if has_missing_category:
        step_counts = pd.read_csv(output / f"QA_stepcounts_{REPORT_DATE}.csv")
        missing = step_counts.loc[step_counts["status"] == "missing_new"]
        assert sorted(missing["pod"]) == ["DC", "OP"]
        assert missing["mean_old"].tolist() == [150, 150]
        assert missing[["mean_new", "diff", "%_diff"]].isna().all().all()

    summary = next(msg for msg in caplog.messages if "result_type" in msg)
    summary = summary.strip().splitlines()
    assert summary[0].split() == ["dataset", "result_type", "status", "rows"]
    assert sorted(tuple(line.split()) for line in summary[1:]) == sorted(expected)


def test_module_help_describes_read_only_comparison(monkeypatch, capsys):
    monkeypatch.setattr(scenarios.az, "connect_to_container", unexpected_access)
    monkeypatch.setattr("nhpy.utils._load_dotenv_file", unexpected_access)
    monkeypatch.setattr(sys, "argv", ["scenarios", "--help"])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(scenarios.__file__, run_name="__main__")
    assert error.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for phrase in ("same-provider", "--output-dir", "without submitting model runs"):
        assert phrase in help_text


@pytest.mark.parametrize(
    "new_path",
    [
        f"{RESULTS_ROOT}/dev/RYY/source/20260102_100000",
        f"{RESULTS_ROOT}/dev/RXX/source/not-a-timestamp",
        f"{RESULTS_ROOT}/dev/RXX/{{scenario}}/20260102_100000",
        f"{RESULTS_ROOT}/dev/RXX/../20260102_100000",
        f"{RESULTS_ROOT}/dev/RXX/source/20260102_100000/default.parquet",
        "other-folder/dev/RXX/source/20260102_100000",
    ],
)
def test_cli_rejects_paths_before_environment_or_storage_access(cli_args, new_path):
    args, _ = cli_args
    args[2] = new_path
    assert scenarios.main() == scenarios.ExitCodes.EXCEPTION_CODE


@pytest.mark.parametrize("error, exit_code", [(AzureError, 2), (KeyboardInterrupt, 130)])
def test_cli_handles_storage_error_and_cancellation(
    monkeypatch, cli_args, error, exit_code
):
    def load_configuration():
        monkeypatch.setenv("AZ_STORAGE_EP", ACCOUNT_URL)
        monkeypatch.setenv("AZ_STORAGE_RESULTS", CONTAINER)

    monkeypatch.setattr(scenarios, "_load_dotenv_file", load_configuration)
    connect = Mock(side_effect=error)
    monkeypatch.setattr(scenarios.az, "connect_to_container", connect)
    assert scenarios.main() == exit_code
    connect.assert_called_once_with(ACCOUNT_URL, CONTAINER)
