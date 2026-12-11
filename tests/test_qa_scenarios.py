"""Offline checks of the original notebook aggregation and two-file export."""

import sys
from contextlib import nullcontext
from datetime import date

import numpy as np
import pandas as pd
import pytest

from nhpy import process_results
from nhpy.qa import scenarios

MODEL_RUN_COUNT = 2
NONZERO_CHANGE = 5.0


def results(kind="default", dataset="RXX"):
    rows = []
    for site, baseline in (("site_a", 100.0), ("site_b", 200.0)):
        for run, value in ((0, baseline), (1, baseline - 10), (2, baseline + 10)):
            if kind == "step_counts" and run == 0:
                continue
            row = {
                "dataset": dataset,
                "sitetret": site,
                "pod": "EL",
                "measure": "admissions",
                "model_run": run,
                "value": value,
            }
            if kind == "step_counts":
                row.update(
                    activity_type="ip",
                    change_factor="activity_avoidance",
                    strategy="example",
                )
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("kind", ["default", "step_counts"])
def test_values_and_aggregation_match_original_notebook(kind):
    old, new = results(kind), results(kind)
    new.loc[new["model_run"] > 0, "value"] *= 0.8
    comparison = scenarios.compare_result_frames(old, new, kind=kind)
    if kind == "default":
        legacy = process_results.compare_results(
            process_results.convert_results_format(old),
            process_results.convert_results_format(new),
        )
        columns = ["baseline_old", "baseline_new", "mean_old", "mean_new", "%_diff"]
    else:
        legacy = process_results.compare_stepcounts(old, new)
        columns = ["mean_old", "mean_new", "%_diff"]
    pd.testing.assert_frame_equal(comparison[columns], legacy[columns])
    assert "sitetret" not in comparison.index.names
    assert comparison["diff"].lt(0).all()
    assert comparison["status"].eq("review_required").all()
    pd.testing.assert_frame_equal(old, results(kind))


@pytest.mark.parametrize(
    "kind, old_mean, new_mean, difference",
    [("default", 300.0, 240.0, -60.0), ("step_counts", 150.0, 120.0, -30.0)],
)
def test_hand_calculated_comparison_values(kind, old_mean, new_mean, difference):
    old, new = results(kind), results(kind)
    new.loc[new["model_run"] > 0, "value"] *= 0.8
    comparison = scenarios.compare_result_frames(old, new, kind=kind)
    np.testing.assert_allclose(
        comparison[["mean_old", "mean_new", "diff", "%_diff"]],
        [[old_mean, new_mean, difference, 20.0]],
    )
    if kind == "default":
        np.testing.assert_allclose(
            comparison[
                ["baseline_old", "baseline_new", "baseline_diff", "baseline_%_diff"]
            ],
            [[300.0, 300.0, 0.0, 0.0]],
        )
    assert comparison["status"].eq("review_required").all()


def test_default_results_combine_sites_as_in_original_notebook():
    old, new = results(), results()
    new.loc[(new["sitetret"] == "site_a") & (new["model_run"] > 0), "value"] += 10
    new.loc[(new["sitetret"] == "site_b") & (new["model_run"] > 0), "value"] -= 10
    comparison = scenarios.compare_result_frames(old, new, kind="default")
    assert comparison["status"].eq("unchanged").all()
    assert comparison["diff"].eq(0).all()


@pytest.mark.parametrize("kind", ["default", "step_counts"])
@pytest.mark.parametrize("value_dtype", ["Int64", "Float64"])
def test_nullable_numeric_dtypes_preserve_aggregated_values(kind, value_dtype):
    old, new = results(kind), results(kind)
    new.loc[new["model_run"] > 0, "value"] -= 10
    ordinary = scenarios.compare_result_frames(old, new, kind=kind)
    old = old.astype({"model_run": "Int64", "value": value_dtype})
    new = new.astype({"model_run": "Int64", "value": value_dtype})
    nullable = scenarios.compare_result_frames(old, new, kind=kind)
    pd.testing.assert_frame_equal(nullable, ordinary, check_dtype=False)


def test_baseline_changes_are_flagged_when_modelled_means_match():
    old, new = results(), results()
    new.loc[new["model_run"] == 0, "value"] *= 0.9
    comparison = scenarios.compare_result_frames(old, new, kind="default")
    assert comparison["diff"].eq(0).all()
    assert comparison["%_diff"].eq(0).all()
    assert comparison["baseline_diff"].lt(0).all()
    np.testing.assert_allclose(comparison["baseline_%_diff"], 10)
    assert comparison["status"].eq("review_required").all()


@pytest.mark.parametrize("kind", ["default", "step_counts"])
def test_missing_zero_category_is_not_converted_to_a_match(kind):
    old = results(kind)
    old["value"] = 0.0
    old.loc[old["sitetret"] == "site_b", "pod"] = "NE"
    new = old.loc[old["pod"] == "EL"].copy()
    new["value"] = NONZERO_CHANGE
    comparison = scenarios.compare_result_frames(old, new, kind=kind).reset_index()
    missing = comparison.loc[comparison["pod"] == "NE"].iloc[0]
    changed = comparison.loc[comparison["pod"] == "EL"].iloc[0]
    assert missing["status"] == "missing_new"
    assert missing["mean_old"] == 0
    assert pd.isna(missing["mean_new"]) and pd.isna(missing["%_diff"])
    assert changed["status"] == "review_required"
    assert pd.isna(changed["%_diff"])
    reversed_comparison = scenarios.compare_result_frames(new, old, kind=kind)
    assert "missing_old" in reversed_comparison["status"].values


def test_zero_to_zero_and_null_strategy_groups_are_preserved():
    frame = results("step_counts")
    frame["value"] = 0.0
    frame["strategy"] = None
    comparison = scenarios.compare_result_frames(frame, frame, kind="step_counts")
    assert len(comparison) == 1
    assert comparison["status"].eq("unchanged").all()
    assert comparison["%_diff"].eq(0).all()
    assert comparison.reset_index()["strategy"].isna().all()


def test_step_counts_keep_the_original_raw_row_weighting():
    old = results("step_counts")
    extra = old.loc[old["sitetret"] == "site_b"].copy()
    extra["sitetret"] = "site_c"
    frame = pd.concat([old, extra], ignore_index=True)
    comparison = scenarios.compare_result_frames(frame, frame, kind="step_counts")
    np.testing.assert_allclose(comparison["mean_old"], frame["value"].mean())


def test_incomplete_or_missing_baselines_and_replicates_are_rejected():
    frame = results()
    with pytest.raises(ValueError, match="coverage"):
        scenarios.compare_result_frames(frame.iloc[1:], frame, kind="default")
    with pytest.raises(ValueError, match="coverage"):
        scenarios.compare_result_frames(
            frame, frame, kind="default", expected_runs=(3, 3)
        )
    with pytest.raises(ValueError, match="duplicate"):
        scenarios.compare_result_frames(
            pd.concat([frame, frame.iloc[:1]]), frame, kind="default"
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, "invalid", True])
def test_invalid_measurements_are_rejected(value):
    frame = results().astype({"value": object})
    frame.loc[0, "value"] = value
    with pytest.raises(ValueError, match="numeric|non-finite"):
        scenarios.compare_result_frames(frame, results(), kind="default")


def test_equal_values_with_different_run_counts_require_review():
    old = results("step_counts")
    old["value"] = 100.0
    new = old.loc[old["model_run"] == 1]
    comparison = scenarios.compare_result_frames(old, new, kind="step_counts")
    assert comparison["diff"].eq(0).all()
    assert comparison["status"].eq("review_required").all()


def selection(*datasets):
    return {
        dataset: {
            "results_path": (
                f"aggregated-model-results/v6.1/{dataset}/source/20260101_100000/"
            ),
            "new_results_path": (
                f"aggregated-model-results/dev/{dataset}/source-testdev/20260102_100000/"
            ),
        }
        for dataset in datasets
    }


def configure_loaders(monkeypatch):
    calls = []
    client = object()

    def load_params(connection, path):
        assert connection is client
        return {
            "dataset": path.split("/")[2],
            "app_version": path.split("/")[1],
            "model_runs": MODEL_RUN_COUNT,
            "scenario": "a-misleading-folder-label",
        }

    def load_results(connection, path, filename="default"):
        assert connection is client
        assert not path.endswith("/")
        calls.append((path, filename))
        return results(filename, path.split("/")[2])

    monkeypatch.setattr(scenarios.az, "load_agg_params", load_params)
    monkeypatch.setattr(scenarios.az, "load_agg_results", load_results)
    return client, calls


def test_all_selected_pairs_are_combined_into_only_two_original_csvs(
    monkeypatch, tmp_path
):
    client, calls = configure_loaders(monkeypatch)
    chosen = selection("RXX", "RYY")
    output = tmp_path / "qa"
    reports = scenarios.compare_scenarios(chosen, output, container_client=client)
    assert len(calls) == len(chosen) * len(reports) * MODEL_RUN_COUNT
    assert set(reports) == {"default_results", "step_counts"}
    assert {path.name for path in output.iterdir()} == {
        f"QA_default_results_{date.today()}.csv",
        f"QA_stepcounts_{date.today()}.csv",
    }
    for name, frame in reports.items():
        assert set(frame.index.get_level_values("dataset")) == set(chosen)
        assert frame["status"].eq("unchanged").all()
        stem = "default_results" if name == "default_results" else "stepcounts"
        filename = f"QA_{stem}_{date.today()}.csv"
        assert set(pd.read_csv(output / filename)["dataset"]) == set(chosen)
    summary = scenarios.summarize_comparisons(reports)
    assert summary["rows"].sum() == sum(len(frame) for frame in reports.values())
    assert set(summary["status"]) == {"unchanged"}
    calls_before = list(calls)
    with pytest.raises(FileExistsError):
        scenarios.compare_scenarios(chosen, output, container_client=client)
    assert calls == calls_before


def test_invalid_inputs_do_not_write_partial_csvs(monkeypatch, tmp_path):
    client, _ = configure_loaders(monkeypatch)
    monkeypatch.setattr(
        scenarios.az, "load_agg_results", lambda *_args, **_kwargs: pd.DataFrame()
    )
    with pytest.raises(ValueError):
        scenarios.compare_scenarios(
            selection("RXX"), tmp_path / "qa", container_client=client
        )
    assert not (tmp_path / "qa").exists()


def test_largest_changes_are_sorted_across_all_scenarios(monkeypatch, tmp_path):
    client, _ = configure_loaders(monkeypatch)
    original_loader = scenarios.az.load_agg_results

    def changed_results(connection, path, filename="default"):
        frame = original_loader(connection, path, filename)
        if path.split("/")[1] == "dev":
            scale = 0.5 if path.split("/")[2] == "RYY" else 0.95
            frame.loc[frame["model_run"] > 0, "value"] *= scale
        return frame

    monkeypatch.setattr(scenarios.az, "load_agg_results", changed_results)
    reports = scenarios.compare_scenarios(
        selection("RXX", "RYY"), tmp_path / "qa", container_client=client
    )
    for frame in reports.values():
        assert frame.index[0][0] == "RYY"
        assert frame["%_diff"].is_monotonic_decreasing


def test_dataset_and_version_identity_are_checked(monkeypatch, tmp_path):
    client, _ = configure_loaders(monkeypatch)
    monkeypatch.setattr(
        scenarios.az,
        "load_agg_params",
        lambda *_args: {
            "dataset": "RYY",
            "app_version": "v6.1",
            "model_runs": MODEL_RUN_COUNT,
        },
    )
    with pytest.raises(ValueError, match="dataset/model version"):
        scenarios.compare_scenarios(
            selection("RXX"), tmp_path / "qa", container_client=client
        )


def test_missing_nullable_dataset_is_rejected_before_relabelling(monkeypatch, tmp_path):
    client, _ = configure_loaders(monkeypatch)
    original_loader = scenarios.az.load_agg_results

    def missing_dataset(connection, path, filename="default"):
        frame = original_loader(connection, path, filename)
        frame["dataset"] = frame["dataset"].astype("string")
        frame.loc[0, "dataset"] = pd.NA
        return frame

    monkeypatch.setattr(scenarios.az, "load_agg_results", missing_dataset)
    output = tmp_path / "qa"
    with pytest.raises(ValueError, match="missing dataset"):
        scenarios.compare_scenarios(selection("RXX"), output, container_client=client)
    assert not output.exists()


def test_export_does_not_overwrite_a_file_created_after_initial_check(
    monkeypatch, tmp_path
):
    client, _ = configure_loaders(monkeypatch)
    output = tmp_path / "qa"
    existing = "Previously generated QA report\n"
    original_to_csv = pd.DataFrame.to_csv

    def racing_writer(frame, path, *args, **kwargs):
        if path.name.startswith("QA_default_results_"):
            path.write_text(existing)
        return original_to_csv(frame, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", racing_writer)
    with pytest.raises(FileExistsError):
        scenarios.compare_scenarios(selection("RXX"), output, container_client=client)
    assert (output / f"QA_default_results_{date.today()}.csv").read_text() == existing
    assert not (output / f"QA_stepcounts_{date.today()}.csv").exists()


@pytest.mark.parametrize("has_changes, expected_exit", [(False, 0), (True, 1)])
def test_cli_prints_summary_without_loading_env_when_configuration_is_exported(
    monkeypatch, tmp_path, has_changes, expected_exit
):
    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    def unexpected_env_load():
        pytest.fail("Exported configuration should not require a .env file")

    monkeypatch.setenv("AZ_STORAGE_EP", "https://example.invalid")
    monkeypatch.setenv("AZ_STORAGE_RESULTS", "synthetic")
    monkeypatch.setattr(scenarios, "_load_dotenv_file", unexpected_env_load)
    monkeypatch.setattr(scenarios, "configure_logging", lambda: None)
    monkeypatch.setattr(scenarios.az, "connect_to_container", lambda *_args: FakeClient())
    reports = {
        "default_results": pd.DataFrame(
            {"status": ["review_required" if has_changes else "unchanged"]},
            index=pd.Index(["RXX"], name="dataset"),
        )
    }
    calls = []

    def compare(chosen, output, *, container_client):
        calls.append(chosen)
        return reports

    monkeypatch.setattr(scenarios, "compare_scenarios", compare)
    pair = selection("RXX")["RXX"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scenarios",
            pair["results_path"],
            pair["new_results_path"],
            "--output-dir",
            str(tmp_path / "qa"),
        ],
    )
    assert scenarios.main() == expected_exit
    assert calls == [{"RXX": pair}]


def test_help_explains_inputs_outputs_and_read_only_behaviour(monkeypatch, capsys):
    def unexpected_access(*_args):
        pytest.fail("--help must not load environment files or access Azure")

    monkeypatch.setattr(scenarios, "_load_dotenv_file", unexpected_access)
    monkeypatch.setattr(scenarios.az, "connect_to_container", unexpected_access)
    monkeypatch.setattr(sys, "argv", ["scenarios", "--help"])
    with pytest.raises(SystemExit) as error:
        scenarios.main()
    assert error.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for phrase in (
        "same-provider",
        "Reference folder",
        "--output-dir",
        "AZ_STORAGE_EP",
        "AZ_STORAGE_RESULTS",
        "without submitting model runs",
        "refuses to overwrite",
        "1 review required",
    ):
        assert phrase in help_text


@pytest.mark.parametrize(
    "new_path",
    [
        "aggregated-model-results/dev/RYY/source/20260102_100000",
        "aggregated-model-results/dev/RXX//20260102_100000",
        "aggregated-model-results//RXX/source/20260102_100000",
        "aggregated-model-results/dev/RXX/source/not-a-timestamp",
        "aggregated-model-results/dev/RXX/{scenario}/20260102_100000",
        "aggregated-model-results/dev/RXX/source/20260102_100000/default.parquet",
        "aggregated-model-results/dev/RXX/../20260102_100000",
        "other-folder/dev/RXX/source/20260102_100000",
    ],
)
def test_invalid_cli_paths_fail_before_environment_or_azure_access(
    monkeypatch, tmp_path, new_path
):
    def unexpected_access(*_args):
        pytest.fail("Invalid paths must fail before environment or Azure access")

    monkeypatch.setattr(scenarios, "_load_dotenv_file", unexpected_access)
    monkeypatch.setattr(scenarios.az, "connect_to_container", unexpected_access)
    monkeypatch.setattr(scenarios, "configure_logging", lambda: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scenarios",
            selection("RXX")["RXX"]["results_path"],
            new_path,
            "--output-dir",
            str(tmp_path / "qa"),
        ],
    )
    assert scenarios.main() == scenarios.ExitCodes.EXCEPTION_CODE
    assert not (tmp_path / "qa").exists()


def test_cli_exports_both_products_and_logs_all_review_categories(
    monkeypatch, tmp_path, caplog
):
    client, calls = configure_loaders(monkeypatch)
    original_loader = scenarios.az.load_agg_results

    def load_results(connection, path, filename="default"):
        frame = original_loader(connection, path, filename)
        # Retain one shared category, and introduce one category unique to each run.
        frame.loc[frame["sitetret"] == "site_b", "pod"] = (
            "NE" if path.split("/")[1] == "dev" else "DC"
        )
        changed = frame.loc[frame["sitetret"] == "site_a"].copy()
        changed["pod"] = "OP"
        if path.split("/")[1] == "dev":
            changed["value"] *= 0.8
        return pd.concat([frame, changed], ignore_index=True)

    def unexpected_submission(*_args, **_kwargs):
        pytest.fail("Completed-run comparison must not submit model runs")

    monkeypatch.setattr(scenarios.az, "load_agg_results", load_results)
    monkeypatch.setattr(
        scenarios.az, "connect_to_container", lambda *_args: nullcontext(client)
    )
    monkeypatch.setattr("nhpy.run_full_results.create_model_run", unexpected_submission)
    monkeypatch.setattr(scenarios, "configure_logging", lambda: None)
    pair = selection("RXX")["RXX"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scenarios",
            pair["results_path"],
            pair["new_results_path"],
            "--output-dir",
            str(tmp_path),
            "--account-url",
            "https://example.invalid",
            "--container",
            "synthetic",
        ],
    )
    caplog.set_level("INFO", logger=scenarios.logger.name)
    assert scenarios.main() == 1
    assert sorted(calls) == sorted(
        (path.rstrip("/"), kind)
        for path in pair.values()
        for kind in ("default", "step_counts")
    )
    assert {path.name for path in tmp_path.glob("*.csv")} == {
        f"QA_default_results_{date.today()}.csv",
        f"QA_stepcounts_{date.today()}.csv",
    }
    for phrase in (
        "default_results",
        "step_counts",
        "unchanged",
        "review_required",
        "missing_old",
        "missing_new",
    ):
        assert phrase in caplog.text
