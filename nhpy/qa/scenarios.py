"""
QA result and step-count comparisons for completed OpenPlan model scenarios.

Compares completed runs for the same provider in Azure Blob Storage.
Default results sum category-level baselines and replicate means by dataset,
point of delivery and measure. Step counts average raw rows across sites and
replicates. Writes QA_default_results_<date>.csv and QA_stepcounts_<date>.csv,
refusing to overwrite existing files, and logs row counts by product and status.

The CSVs contain old/new values, differences and review flags. Missing categories
remain missing; invalid data, duplicates and incomplete replicate coverage are
rejected. Exact matches are labelled unchanged; flags support human QA review.
No model runs are submitted or Azure data modified. Imports do not load .env or
contact Azure.

Usage:
    # CLI usage
    uv run python -m nhpy.qa.scenarios OLD_PATH NEW_PATH --output-dir results/qa
    uv run python -m nhpy.qa.scenarios --help

    # Both paths identify completed-run folders for the same provider:
    # aggregated-model-results/VERSION/PROVIDER/SCENARIO/YYYYMMDD_HHMMSS

    # Programmatic usage with chosen paths and a connected ContainerClient
    from nhpy.qa.scenarios import compare_scenarios, summarize_comparisons
    results_dict = {"RXX": {"results_path": old_path, "new_results_path": new_path}}
    reports = compare_scenarios(
        results_dict, "results/qa", container_client=results_connection
    )
    summary = summarize_comparisons(reports)

Configuration:
    Set environment variables: AZ_STORAGE_EP, AZ_STORAGE_RESULTS
    Or override them with CLI options --account-url and --container.
    The CLI loads .env if storage configuration is missing.
    Authentication uses DefaultAzureCredential (e.g. `az login`).
    Programmatic callers supply a connected Azure ContainerClient; results_dict
    maps provider codes to results_path and new_results_path for each pair.

Exit codes:
    0: CSVs exported successfully, all compared values unchanged
    1: CSVs exported successfully, one or more rows require review
    2: Error occurred (invalid inputs, existing output files, Azure errors, etc.)
    130: Operation cancelled (Ctrl+C)
"""

import argparse
import os
import sys
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from azure.core.exceptions import AzureError
from azure.storage.blob import ContainerClient

from nhpy import az
from nhpy.config import Constants, ExitCodes
from nhpy.run_full_results import _extract_scenario_components
from nhpy.utils import _load_dotenv_file, configure_logging, get_logger

logger = get_logger(__name__)
DEFAULT_KEYS = ["dataset", "pod", "measure"]
STEP_KEYS = ["dataset", "activity_type", "pod", "change_factor", "strategy", "measure"]


def _validate_results_path(path: str) -> str:
    """Validate a completed-run folder with the shared parser; return its dataset."""
    if not isinstance(path, str):
        raise ValueError("Results paths must be strings")
    parts = path.rstrip("/").split("/")
    if (
        len(parts) != Constants.PATH_DEPTH
        or any(not part or part in {".", ".."} for part in parts)
        or "{" in path
        or "}" in path
    ):
        raise ValueError("Supply complete results paths without placeholders")
    _, dataset, _, timestamp = _extract_scenario_components(path)
    datetime.strptime(timestamp, "%Y%m%d_%H%M%S")
    return dataset


def _validate_frame(frame: pd.DataFrame, kind: str, expected: int) -> list[str]:
    keys = DEFAULT_KEYS if kind == "default" else STEP_KEYS
    required = set(keys) | {"sitetret", "model_run", "value"}
    if not frame.columns.is_unique or required - set(frame.columns) or frame.empty:
        raise ValueError(
            f"{kind}: empty results, missing columns or duplicate column names"
        )
    for column in ("model_run", "value"):
        values = pd.Series(frame[column])
        if (
            not pd.api.types.is_numeric_dtype(values)
            or pd.api.types.is_bool_dtype(values)
            or pd.api.types.is_complex_dtype(values)
        ):
            raise ValueError(f"{kind}: {column} must be real numeric data")
        if values.isna().any() or not pd.Series(np.isfinite(values)).all():
            raise ValueError(f"{kind}: {column} contains missing or non-finite values")
    runs = pd.Series(frame["model_run"])
    if runs.lt(0).any() or runs.mod(1).ne(0).any():
        raise ValueError(f"{kind}: model_run must contain non-negative integers")
    if kind == "step_counts" and runs.eq(0).any():
        raise ValueError(
            "step_counts: baseline rows must not be averaged with model runs"
        )
    dimensions = sorted(set(frame.columns) - {"model_run", "value"})
    if "statistic" in dimensions or frame.duplicated(dimensions + ["model_run"]).any():
        raise ValueError(f"{kind}: duplicate records or reserved statistic column")
    if isinstance(expected, bool) or not isinstance(expected, int) or expected <= 0:
        raise ValueError("Expected model-run counts must be positive integers")
    required_count = expected + (kind == "default")
    sizes = pd.Series(frame.groupby(dimensions, dropna=False, observed=True).size())
    if (
        int(pd.Series(runs[runs.gt(0)]).nunique()) != expected
        or not sizes.eq(required_count).all()
        or (kind == "default" and not runs.eq(0).any())
    ):
        raise ValueError(f"{kind}: incomplete baseline or model-run coverage")
    return dimensions


def _aggregate(frame: pd.DataFrame, kind: str, expected: int) -> pd.DataFrame:
    dimensions = _validate_frame(frame, kind, expected)
    if kind == "step_counts":
        return pd.Series(
            frame.groupby(STEP_KEYS, dropna=False, observed=True)["value"].mean()
        ).to_frame("mean")
    statistics = frame.assign(
        statistic=np.where(frame["model_run"] == 0, "baseline", "mean")
    )
    categories = pd.Series(
        statistics.groupby(dimensions + ["statistic"], dropna=False, observed=True)[
            "value"
        ].mean()
    ).unstack("statistic")
    return pd.DataFrame(
        categories.reset_index()
        .groupby(DEFAULT_KEYS, dropna=False, observed=True)[["baseline", "mean"]]
        .sum(min_count=1)
    )


def _percent_difference(old: pd.Series, new: pd.Series) -> pd.Series:
    percent = 100 * (new - old) / old.abs().replace(0, np.nan)
    return percent.mask(old.eq(0) & new.eq(0), 0).abs()


def _sort_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    percentages = [column for column in ("%_diff", "baseline_%_diff") if column in frame]
    return (
        frame.assign(
            _unchanged=frame["status"].eq("unchanged"),
            _rank=frame[percentages].max(axis=1),
        )
        .sort_values(
            ["_unchanged", "_rank"],
            ascending=[True, False],
            na_position="first",
            kind="stable",
        )
        .drop(columns=["_unchanged", "_rank"])
        .sort_index(axis=1)
    )


def compare_result_frames(
    old: pd.DataFrame,
    new: pd.DataFrame,
    *,
    kind: Literal["default", "step_counts"],
    expected_runs: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Keep the original grouped values and add differences/status flags.

    Raw frames include dataset. `%_diff` remains the absolute percentage change
    in modelled mean. `diff` is new minus old; default results also contain
    `baseline_diff` and `baseline_%_diff`. Zero to nonzero percentages are undefined.
    Missing aggregate categories remain missing; incomplete raw inputs are rejected.
    Exact matches are labelled unchanged, not accepted or statistically equivalent.
    """
    if kind not in {"default", "step_counts"}:
        raise ValueError("Result kind must be default or step_counts")
    if any("model_run" not in frame for frame in (old, new)):
        raise ValueError(f"{kind}: missing model_run column")
    counts = expected_runs or tuple(
        int(frame.loc[frame["model_run"].ne(0), "model_run"].nunique())
        for frame in (old, new)
    )
    aggregates = [
        _aggregate(frame, kind, count)
        for frame, count in zip((old, new), counts, strict=True)
    ]
    combined = aggregates[0].merge(
        aggregates[1],
        left_index=True,
        right_index=True,
        how="outer",
        suffixes=("_old", "_new"),
        indicator=True,
        validate="one_to_one",
    )
    combined.columns.name = None
    combined["diff"] = combined["mean_new"] - combined["mean_old"]
    combined["%_diff"] = _percent_difference(
        pd.Series(combined["mean_old"]), pd.Series(combined["mean_new"])
    )
    equal = combined["diff"].eq(0) & (counts[0] == counts[1])
    if kind == "default":
        combined["baseline_diff"] = combined["baseline_new"] - combined["baseline_old"]
        combined["baseline_%_diff"] = _percent_difference(
            pd.Series(combined["baseline_old"]), pd.Series(combined["baseline_new"])
        )
        equal &= combined["baseline_diff"].eq(0)
    combined["status"] = "review_required"
    combined.loc[equal & combined["_merge"].eq("both"), "status"] = "unchanged"
    combined.loc[combined["_merge"].eq("left_only"), "status"] = "missing_new"
    combined.loc[combined["_merge"].eq("right_only"), "status"] = "missing_old"
    return _sort_comparison(combined.drop(columns="_merge"))


def summarize_comparisons(reports: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Return row counts for display, without producing another report file."""
    combined = pd.concat(
        [frame.reset_index().assign(result_type=name) for name, frame in reports.items()],
        ignore_index=True,
    )
    return (
        combined.groupby(["dataset", "result_type", "status"], dropna=False)
        .agg(rows=("status", "size"))
        .reset_index()
    )


def _read_params(client: ContainerClient, path: str) -> dict[str, Any]:
    params = az.load_agg_params(client, path)
    version, dataset, _, _ = _extract_scenario_components(path)
    if (
        not isinstance(params, dict)
        or params.get("dataset") != dataset
        or params.get("app_version") != version
    ):
        raise ValueError("Saved dataset/model version does not match the results path")
    count = params.get("model_runs")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("Saved model_runs must be a positive integer")
    return params


def compare_scenarios(
    results_dict: Mapping[str, Mapping[str, Any]],
    output_dir: str | Path,
    *,
    container_client: ContainerClient,
) -> dict[str, pd.DataFrame]:
    """Combine selected pairs into the notebook's two dated CSVs.

    Each provider entry has results_path and new_results_path for completed runs.
    Existing same-day CSVs are preserved. Folder labels may differ from saved scenario
    names, but dataset/version identities must agree. This only reads completed results.
    """
    if not results_dict:
        raise ValueError("Select at least one completed scenario pair")
    output = Path(output_dir)
    today = date.today()
    targets = {
        "default_results": output / f"QA_default_results_{today}.csv",
        "step_counts": output / f"QA_stepcounts_{today}.csv",
    }
    if any(path.exists() for path in targets.values()):
        raise FileExistsError(
            "Same-day QA files already exist; choose another output directory"
        )
    comparisons: dict[str, list[pd.DataFrame]] = {name: [] for name in targets}
    for dataset, entry in results_dict.items():
        paths = []
        for key in ("results_path", "new_results_path"):
            path = entry[key]
            if _validate_results_path(path) != dataset:
                raise ValueError("Both results paths must match the selected dataset")
            paths.append(path.rstrip("/"))
        params = [_read_params(container_client, path) for path in paths]
        counts = (params[0]["model_runs"], params[1]["model_runs"])
        products: tuple[tuple[Literal["default", "step_counts"], str], ...] = (
            ("default", "default_results"),
            ("step_counts", "step_counts"),
        )
        for filename, product in products:
            frames = [
                az.load_agg_results(container_client, path, filename=filename)
                for path in paths
            ]
            for frame in frames:
                if "dataset" in frame:
                    identifiers = pd.Series(frame["dataset"])
                    if identifiers.isna().any() or not identifiers.eq(dataset).all():
                        raise ValueError("Results contain a different or missing dataset")
            comparisons[product].append(
                compare_result_frames(
                    frames[0].assign(dataset=dataset),
                    frames[1].assign(dataset=dataset),
                    kind=filename,
                    expected_runs=counts,
                )
            )
    reports = {
        name: _sort_comparison(pd.concat(frames)) for name, frames in comparisons.items()
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in reports.items():
        frame.to_csv(targets[name], mode="x")
    return reports


def main() -> int:
    """Exit 0 for unchanged values, 1 for review rows, 2 for invalid/failed input."""
    parser = argparse.ArgumentParser(
        description="Compare results and step counts of completed same-provider runs.",
        epilog=(
            "Reads Azure without submitting model runs. Writes QA_default_results_<date>"
            ".csv and QA_stepcounts_<date>.csv; refuses to overwrite existing files. "
            "Exit codes: 0 unchanged, 1 review required (CSVs exported), "
            "2 invalid input or failure, 130 cancelled."
        ),
    )
    parser.add_argument(
        "old_path",
        help=(
            "Reference folder: aggregated-model-results/VERSION/PROVIDER/SCENARIO/"
            "TIMESTAMP, with timestamp YYYYMMDD_HHMMSS"
        ),
    )
    parser.add_argument("new_path", help="Comparison folder for the same provider")
    parser.add_argument(
        "--output-dir", required=True, help="Local directory for the two dated CSVs"
    )
    parser.add_argument(
        "--account-url", help="Blob account URL; defaults to AZ_STORAGE_EP"
    )
    parser.add_argument(
        "--container", help="Results container; defaults to AZ_STORAGE_RESULTS"
    )
    args = parser.parse_args()
    configure_logging()
    try:
        dataset = _validate_results_path(args.old_path)
        if _validate_results_path(args.new_path) != dataset:
            raise ValueError("Both results paths must belong to the same dataset")
        if not (
            (args.account_url or os.getenv("AZ_STORAGE_EP"))
            and (args.container or os.getenv("AZ_STORAGE_RESULTS"))
        ):
            _load_dotenv_file()
        selection = {
            dataset: {"results_path": args.old_path, "new_results_path": args.new_path}
        }
        with az.connect_to_container(
            args.account_url or os.getenv("AZ_STORAGE_EP"),
            args.container or os.getenv("AZ_STORAGE_RESULTS"),
        ) as client:
            reports = compare_scenarios(
                selection, args.output_dir, container_client=client
            )
        logger.info("\n%s", summarize_comparisons(reports).to_string(index=False))
        return (
            ExitCodes.ERROR_CODE
            if any(frame["status"].ne("unchanged").any() for frame in reports.values())
            else ExitCodes.SUCCESS_CODE
        )
    except (AzureError, ValueError, OSError, TypeError, KeyError):
        logger.error(
            "Comparison failed; check configuration, input files and output paths"
        )
        return ExitCodes.EXCEPTION_CODE
    except KeyboardInterrupt:
        return ExitCodes.SIGINT_CODE


if __name__ == "__main__":
    sys.exit(main())
