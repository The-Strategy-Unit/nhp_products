"""
QA data checks for OpenPlan model data (>= v3.0).

Compares two versions of OpenPlan model data in Azure Blob Storage
(default: `dev` against the latest release), across inpatients, outpatients, A&E activity,
and mitigator strategies (activity avoidance / efficiencies). Writes a
comparison CSV per activity type / mitigator set to a results directory, and
reports differences and dataset coverage for the selected versions.

This replaces the Databricks notebook at
notebooks/QA_prerelease-data-checks/QA_data_checks.ipynb, which relied on
`/Volumes/nhp/model_data/files/...` (a Databricks Unity Catalog volume) and
`dbutils`. This module reads the same data from Azure Blob Storage directly,
using the existing Azure client with projected Parquet range reads, so it can run locally.

Usage:
    # CLI usage
    uv run python -m nhpy.qa.data
    uv run python -m nhpy.qa.data --year 2024 --output-dir results
    uv run python -m nhpy.qa.data --compare-version v3.4.0
    uv run python -m nhpy.qa.data --base-version v6.0.0 --target-version v6.2.0

    # Programmatic usage
    from nhpy.qa.data import run_qa_checks
    run_qa_checks(year=2024, output_dir="results")

Configuration:
    Set environment variables: AZ_STORAGE_EP, AZ_STORAGE_DATA
    Or provide credentials via function arguments or CLI options.
    Authentication uses DefaultAzureCredential (e.g. `az login`).

Exit codes:
    0: Ran successfully, selected versions matched everywhere
    1: Ran successfully, but one or more mismatches were found (see logs/CSVs)
    2: Error occurred (authentication, network, missing data, etc.)
    130: Operation cancelled (Ctrl+C)
"""

# %%
import argparse
import os
import sys
from contextlib import closing
from datetime import datetime
from decimal import Decimal
from logging import INFO
from pathlib import Path

import pandas as pd
from azure.core.exceptions import (
    AzureError,
    ClientAuthenticationError,
    ResourceNotFoundError,
)
from packaging.version import Version

from nhpy.az import connect_to_container, list_all_versions
from nhpy.config import EmptyContainerError, ExitCodes
from nhpy.qa import _data_stream as _stream
from nhpy.utils import _load_dotenv_file, configure_logging, get_logger

# %%
__all__ = ["run_qa_checks"]

# %%
logger = get_logger()

DEFAULT_YEAR = 2024


def _latest_version(container_client) -> str:
    """Find the latest `vX.Y.Z`-style version folder at the container root."""
    versions = [v for v in list_all_versions(container_client) if v.startswith("v")]
    if not versions:
        raise EmptyContainerError(
            container_name=container_client.container_name, path="/"
        )
    # sorts correctly for simple vMAJOR.MINOR.PATCH strings of equal width;
    # falls back to lexicographic order otherwise
    try:
        return max(versions, key=lambda v: Version(v.lstrip("v")))
    except Exception:
        return sorted(versions)[-1]


# %%
# --- Aggregation functions (unchanged logic from the original notebook) --


def _aggregate_data_ip(data: pd.DataFrame, version: str) -> pd.DataFrame:
    data = data.copy()
    data["beddays"] = data["speldur"] + 1
    aggregated = pd.DataFrame(data.groupby("pod").agg({"rn": "count", "beddays": "sum"}))
    return aggregated.rename(
        columns={"rn": f"{version}_admissions", "beddays": f"{version}_beddays"}
    )


def _aggregate_data_op(data: pd.DataFrame, version: str) -> pd.DataFrame:
    aggregated = pd.DataFrame(
        data.groupby("pod").agg({"attendances": "sum", "tele_attendances": "sum"})
    )
    return aggregated.rename(
        columns={
            "attendances": f"{version}_attendances",
            "tele_attendances": f"{version}_tele_attendances",
        }
    )


def _aggregate_data_aae(data: pd.DataFrame, version: str) -> pd.DataFrame:
    aggregated = pd.DataFrame(data.groupby(["pod", "group"]).agg({"arrivals": "sum"}))
    return aggregated.rename(columns={"arrivals": f"{version}_arrivals"})


def _validate_version(version: str) -> None:
    """Accept dev or a release version stored in a single folder."""
    if version == "dev":
        return
    if not version.startswith("v") or version != version.strip():
        raise ValueError("Version must be 'dev' or a release folder such as v6.0.0")
    # Version rejects paths and malformed releases without changing the blob prefix.
    Version(version)


def _select_target_version(
    base_version: str, target_version: str | None, compare_version: str | None
) -> str | None:
    """Validate explicit version selection before environment or storage access."""
    if compare_version is not None and target_version is not None:
        raise ValueError("Supply only one of compare_version and target_version")
    target_version = target_version if target_version is not None else compare_version
    _validate_version(base_version)
    if target_version is not None:
        _validate_version(target_version)
        if base_version == target_version:
            raise ValueError("Base and target versions must differ")

    return target_version


# %%
def run_qa_checks(  # noqa: PLR0913 - Preserve positional API with keyword-only selection.
    year: int = DEFAULT_YEAR,
    compare_version: str | None = None,
    output_dir: str = "results",
    account_url: str | None = None,
    container_name: str | None = None,
    *,
    base_version: str = "dev",
    target_version: str | None = None,
) -> bool:
    """Run all QA comparisons and write comparison CSVs.

    Args:
        year: fyear to check (default 2024)
        compare_version: backwards-compatible alias for target_version.
            Supply only one of these arguments.
        base_version: first version folder (default: dev).
        target_version: second version folder (default: latest released version).
        output_dir: directory to write CSVs to (created if missing). Existing
            dated CSVs are never overwritten. An error can leave partial output.
        account_url: Azure Storage account URL (default: AZ_STORAGE_EP)
        container_name: Azure Storage container name (default: AZ_STORAGE_DATA)

    Returns:
        bool: True if the selected versions matched everywhere,
            False if any mismatch was found (CSVs are still written either way)
    """
    target_version = _select_target_version(base_version, target_version, compare_version)

    _load_dotenv_file()
    account_url = account_url or os.getenv("AZ_STORAGE_EP")
    container_name = container_name or os.getenv("AZ_STORAGE_DATA")
    if not account_url or not container_name:
        raise ValueError("AZ_STORAGE_EP and AZ_STORAGE_DATA are required")
    with closing(connect_to_container(account_url, container_name)) as container_client:
        if target_version is None:
            target_version = _latest_version(container_client)
            _validate_version(target_version)
            if base_version == target_version:
                raise ValueError("Base and target versions must differ")
        versions = [base_version, target_version]
        logger.info("Comparing %s against %s", *versions)
        return _run_checks(container_client, versions, year, Path(output_dir))


def _export(path, frame, versions, *, mitigators=False):
    """Write exclusively, then verify CSV keys, version columns and numeric pairs."""
    if frame.empty or not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError("Empty or duplicate comparison data")
    keys = list(frame.index.names)
    if any(key is None for key in keys) or len(set(keys)) != len(keys):
        raise ValueError("Comparison keys must have unique names")
    if set(keys) & set(frame.columns):
        raise ValueError("Comparison keys overlap value columns")

    def columns(version):
        """Map unversioned measure names to their activity or mitigator CSV columns."""
        if mitigators:
            return {
                column.removesuffix("_" + version): column
                for column in frame
                if column.endswith("_" + version)
            }
        return {
            column.removeprefix(version + "_"): column
            for column in frame
            if column.startswith(version + "_")
        }

    left, right = (columns(version) for version in versions)
    if not left or left.keys() != right.keys() or len(frame.columns) != 2 * len(left):
        raise ValueError("Unexpected version columns")
    frame.to_csv(path, mode="x", encoding="utf-8")
    saved = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(saved) != keys + list(frame.columns) or len(saved) != len(frame):
        raise ValueError("CSV structure changed")
    if saved.duplicated(keys).any():
        raise ValueError("Duplicate CSV keys")
    return _verify_values(saved, left, right, path)


def _verify_values(saved, left, right, path):
    """Compare saved numbers exactly and flag differences or one-sided values."""
    changed = missing = paired = 0
    for measure in left:
        for a, b in zip(saved[left[measure]], saved[right[measure]], strict=True):
            if a and b:
                first, second = Decimal(a), Decimal(b)
                if not first.is_finite() or not second.is_finite():
                    raise ValueError("Non-finite comparison value")
                paired += 1
                changed += first != second
            elif a or b:
                if not Decimal(a or b).is_finite():
                    raise ValueError("Non-finite comparison value")
                missing += 1
    if not (paired or missing):
        raise ValueError("No comparison values")
    logger.info(
        "%s: %d differing pairs, %d one-sided values", path.name, changed, missing
    )
    return not (changed or missing)


def _run_checks(client, versions, year, out_dir):
    """Generate and verify all six reports, including dataset coverage differences."""
    stamp = datetime.now().strftime("%Y-%m-%d")
    names = ("ip", "op", "aae", "ip_mitigators", "op_mitigators", "aae_mitigators")
    paths = {name: out_dir / f"{stamp}_QA_{name}.csv" for name in names}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(
            "QA output already exists; choose a separate output directory"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    matched = True
    aggregates = {
        "ip": _aggregate_data_ip,
        "op": _aggregate_data_op,
        "aae": _aggregate_data_aae,
    }
    for name, aggregate in aggregates.items():
        frame, national, coverage_matches = _stream.activity(
            client, versions, year, name, aggregate
        )
        matched = matched and coverage_matches
        activity_matched = _export(paths[name], frame, versions)
        matched = matched and activity_matched
        if national:
            report = _stream.compare_mitigators(national, versions).sort_index(axis=1)
            mitigators_matched = _export(
                paths[f"{name}_mitigators"], report, versions, mitigators=True
            )
            matched = matched and mitigators_matched
    strategies = {
        version: pd.concat(
            [
                _stream.ip_strategies(client, version, year, kind)
                for kind in _stream.STRATEGIES
            ]
        )
        for version in versions
    }
    ip_mitigators_comparison = _stream.compare_mitigators(strategies, versions)
    ip_mitigators_matched = _export(
        paths["ip_mitigators"],
        ip_mitigators_comparison,
        versions,
        mitigators=True,
    )
    matched = matched and ip_mitigators_matched
    logger.info(
        "All six CSVs verified. %s", "All match." if matched else "Review differences."
    )
    return bool(matched)


# %%
def main(level: int = INFO) -> int:
    """CLI entry point when module is run directly."""
    configure_logging(level)

    parser = argparse.ArgumentParser(
        description="Compare two OpenPlan model data versions in Azure Blob Storage, "
        "writing comparison CSVs (default: dev against the latest release)."
    )
    parser.add_argument(
        "--year",
        type=int,
        default=DEFAULT_YEAR,
        help=f"fyear to check (default {DEFAULT_YEAR})",
    )
    parser.add_argument(
        "--base-version",
        default="dev",
        help="Base version folder (default: dev)",
    )
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--target-version",
        help="Target version folder (default: latest released version found)",
    )
    target.add_argument(
        "--compare-version",
        help="Backwards-compatible alias for --target-version",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory to write comparison CSVs to (default: results). "
        "Existing dated CSVs are never overwritten.",
    )
    parser.add_argument("--account-url", help="Azure Storage account URL")
    parser.add_argument("--container", help="Azure Storage container name")

    args = parser.parse_args()

    try:
        matched = run_qa_checks(
            year=args.year,
            base_version=args.base_version,
            target_version=(
                args.target_version
                if args.target_version is not None
                else args.compare_version
            ),
            output_dir=args.output_dir,
            account_url=args.account_url,
            container_name=args.container,
        )
        return ExitCodes.SUCCESS_CODE if matched else ExitCodes.ERROR_CODE
    except (
        ValueError,
        ClientAuthenticationError,
        ResourceNotFoundError,
        AzureError,
        EmptyContainerError,
        OSError,
    ) as e:
        logger.error(
            "QA stopped (%s). Check configuration, Azure access, input schemas and "
            "the output directory (choose a new directory if CSVs already exist). "
            "Output may be incomplete.",
            type(e).__name__,
        )
        return ExitCodes.EXCEPTION_CODE
    except KeyboardInterrupt:
        logger.info("Operation cancelled by user")
        return ExitCodes.SIGINT_CODE


# %%
if __name__ == "__main__":
    sys.exit(main(level=INFO))
