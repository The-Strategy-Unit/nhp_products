"""Offline regression checks for data QA aggregation and version comparisons."""

import os
from datetime import datetime
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from azure.core import MatchConditions
from azure.core.exceptions import ResourceModifiedError

from nhpy.config import EmptyContainerError, ExitCodes


@pytest.fixture
def qa_data():
    """Import data QA with environment loading disabled throughout each test."""
    # Keep environment loading patched for the full test, including execution.
    source = Path(__file__).resolve().parents[1] / "nhpy/qa/data.py"
    spec = spec_from_file_location("qa_data_under_test", source)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    with patch("nhpy.utils._load_dotenv_file"):
        spec.loader.exec_module(module)
        yield module


@pytest.mark.parametrize(
    "versions, expected",
    [(["dev", "v6.9.0", "v6.10.0"], "v6.10.0"), (["v6.2.0", "v6.invalid"], "v6.invalid")],
)
def test_latest_version_preserves_semantic_sort_and_legacy_fallback(
    qa_data, monkeypatch, versions, expected
):
    monkeypatch.setattr(qa_data, "list_all_versions", lambda _client: versions)
    assert qa_data._latest_version(object()) == expected


def test_no_released_versions_preserves_exception(qa_data, monkeypatch):
    monkeypatch.setattr(qa_data, "list_all_versions", lambda _client: ["dev"])
    with pytest.raises(EmptyContainerError):
        qa_data._latest_version(type("Container", (), {"container_name": "synthetic"})())


@pytest.mark.parametrize(
    "selection",
    [
        {"base_version": "../v6.0.0"},
        {"target_version": "v6.2.0/ip"},
        {"base_version": ""},
        {"target_version": "latest"},
        {"compare_version": "v6.2.0", "target_version": "v6.1.0"},
        {"base_version": "v6.2.0", "target_version": "v6.2.0"},
    ],
)
def test_invalid_selection_rejected_before_environment_or_storage(
    qa_data, monkeypatch, tmp_path, selection
):
    def unexpected(*_args):
        pytest.fail("Invalid selection reached environment or storage")

    monkeypatch.setattr(qa_data, "_load_dotenv_file", unexpected)
    monkeypatch.setattr(qa_data, "connect_to_container", unexpected)
    with pytest.raises(ValueError):
        qa_data.run_qa_checks(output_dir=str(tmp_path / "output"), **selection)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("target_option", ["--target-version", "--compare-version"])
@pytest.mark.parametrize("matched, expected", [(True, 0), (False, 1)])
def test_cli_forwards_version_selection(
    qa_data, monkeypatch, target_option, matched, expected
):
    monkeypatch.setattr(
        "sys.argv",
        ["nhpy.qa.data", "--base-version", "v6.0.0", target_option, "v6.2.0"],
    )

    def run(**kwargs):
        assert kwargs["base_version"] == "v6.0.0"
        assert kwargs["target_version"] == "v6.2.0"
        return matched

    monkeypatch.setattr(qa_data, "run_qa_checks", run)
    assert qa_data.main() == expected


@pytest.mark.parametrize("target", ["", "../v6.2.0", "dev"])
def test_cli_invalid_target_returns_error_without_loading_environment(
    qa_data, monkeypatch, target
):
    monkeypatch.setattr("sys.argv", ["nhpy.qa.data", "--target-version", target])

    def unexpected():
        pytest.fail("Invalid CLI selection loaded environment")

    monkeypatch.setattr(qa_data, "_load_dotenv_file", unexpected)
    assert qa_data.main() == ExitCodes.EXCEPTION_CODE


@pytest.mark.parametrize("error_type", [FileExistsError, PermissionError, OSError])
def test_cli_handles_filesystem_errors(qa_data, monkeypatch, capsys, error_type):
    monkeypatch.setattr("sys.argv", ["nhpy.qa.data"])

    def fail(**_kwargs):
        raise error_type("synthetic-sensitive-path")

    monkeypatch.setattr(qa_data, "run_qa_checks", fail)
    assert qa_data.main() == ExitCodes.EXCEPTION_CODE
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert error_type.__name__ in output
    assert "synthetic-sensitive-path" not in output


def test_cli_does_not_hide_programming_errors(qa_data, monkeypatch):
    monkeypatch.setattr("sys.argv", ["nhpy.qa.data"])

    def fail(**_kwargs):
        raise AttributeError("synthetic programming error")

    monkeypatch.setattr(qa_data, "run_qa_checks", fail)
    with pytest.raises(AttributeError, match="synthetic programming error"):
        qa_data.main()


@pytest.fixture
def blob_container():
    """Real Parquet bytes behind an offline, ETag-checking Azure range client."""

    class Container:
        """Serve in-memory Parquet blobs and record listing and range requests."""

        container_name = "synthetic"

        def __init__(self):
            """Start with no blobs, requests or closed-client state."""
            self.files = {}
            self.listings = []
            self.downloads = []
            self.closed = False

        def add(self, name, data, row_group_size=2):
            """Encode a frame as Parquet with controllable row-group boundaries."""
            sink = pa.BufferOutputStream()
            table = pa.Table.from_pandas(data, preserve_index=False)
            pq.write_table(table, sink, row_group_size=row_group_size)
            self.files[name] = sink.getvalue().to_pybytes()

        def list_blobs(self, *, name_starts_with):
            """Return matching blob metadata in stable order without Azure access."""
            self.listings.append(name_starts_with)
            return [
                SimpleNamespace(name=name, size=len(data), etag="synthetic-etag")
                for name, data in sorted(self.files.items())
                if name.startswith(name_starts_with)
            ]

        def download_blob(self, name, *, offset, length, etag, match_condition):
            """Serve a recorded byte range after checking the expected ETag condition."""
            assert etag == "synthetic-etag"
            assert match_condition == MatchConditions.IfNotModified
            self.downloads.append((name, offset, length))
            return SimpleNamespace(
                readall=lambda: self.files[name][offset : offset + length]
            )

        def close(self):
            """Record client cleanup so tests can assert it occurs on every exit."""
            self.closed = True

    return Container()


@pytest.fixture
def qa_client(qa_data, blob_container, monkeypatch):
    """Route the QA entry point through the offline blob client."""
    monkeypatch.setattr(qa_data, "connect_to_container", lambda *_: blob_container)
    return qa_data, blob_container


def activity_frame(name):
    """Supply small activity frames with differing counts and eligibility flags."""
    if name == "ip":
        return pd.DataFrame({"pod": ["EL", "EL"], "rn": [1, None], "speldur": [0, 2]})
    if name == "op":
        return pd.DataFrame(
            {
                "pod": ["OP", "OP"],
                "type": ["A", "A"],
                "attendances": [10, 20],
                "tele_attendances": [1, 2],
                "has_procedures": [False, True],
                "is_first": [True, False],
                "is_cons_cons_ref": [False, False],
                "is_gp_ref": [True, False],
            }
        )
    return pd.DataFrame(
        {
            "pod": ["AAE", "AAE"],
            "group": ["adult", "adult"],
            "arrivals": [5, 7],
            "hsagrp": ["A", "A"],
            "is_discharged_no_treatment": [True, False],
            "is_frequent_attender": [False, True],
            "is_left_before_treatment": [False, False],
            "is_low_cost_referred_or_discharged": [True, True],
        }
    )


def populate_blobs(client, versions=("v6.0.0", "v6.2.0")):
    """Populate both releases with activity and strategy files for all six reports."""
    for version in versions:
        for name in ("ip", "op", "aae"):
            client.add(
                f"{version}/{name}/fyear=2024/dataset=RXX/0.parquet",
                activity_frame(name),
                row_group_size=1,
            )
        for strategy in (
            "ip_activity_avoidance_strategies",
            "ip_efficiencies_strategies",
        ):
            client.add(
                f"{version}/{strategy}/fyear=2024/0.parquet",
                pd.DataFrame(
                    {
                        "strategy": [strategy, strategy],
                        "rn": [1, None],
                        "sample_rate": [0.1, 0.2],
                    }
                ),
                row_group_size=1,
            )


def test_streaming_union_csv_and_single_pass(
    qa_data, monkeypatch, tmp_path, blob_container
):
    client = blob_container
    populate_blobs(client)
    client.add("v6.0.0/ip/fyear=2024/dataset=RYY/0.parquet", activity_frame("ip"))
    client.add("v6.2.0/ip/fyear=2024/dataset=RZZ/0.parquet", activity_frame("ip"))
    monkeypatch.setattr(qa_data, "connect_to_container", lambda *_: client)
    assert not qa_data.run_qa_checks(
        base_version="v6.0.0",
        target_version="v6.2.0",
        output_dir=str(tmp_path),
        account_url="https://example.invalid",
        container_name="synthetic",
    )
    assert client.closed
    expected_listings = 2 * (
        len(qa_data._stream.COLUMNS) + len(qa_data._stream.STRATEGIES)
    )
    assert len(client.listings) == len(set(client.listings)) == expected_listings
    # These small files fit in the cached footer: one download serves all columns/groups.
    assert len(client.downloads) == len(client.files)
    ip = pd.read_csv(next(tmp_path.glob("*_QA_ip.csv")), keep_default_na=False)
    assert set(ip["trust"]) == {"RXX", "RYY", "RZZ"}
    assert ip.loc[ip.trust == "RYY", "v6.2.0_admissions"].item() == ""
    assert ip.loc[ip.trust == "RZZ", "v6.0.0_admissions"].item() == ""
    assert ip.loc[ip.trust == "RXX", "v6.0.0_beddays"].item() == "4"


@pytest.mark.parametrize(
    "version_case",
    [
        ({"compare_version": "v6.1.0"}, "dev", "v6.1.0", False),
        ({}, "dev", "v6.2.0", False),
        ({"base_version": "v6.0.0"}, "v6.0.0", "v6.2.0", False),
        (
            {"base_version": "v6.0.0", "target_version": "v6.2.0"},
            "v6.0.0",
            "v6.2.0",
            False,
        ),
        (
            {"base_version": "v6.0.0", "target_version": "v6.2.0"},
            "v6.0.0",
            "v6.2.0",
            True,
        ),
    ],
    ids=[
        "legacy-target",
        "defaults",
        "base-only",
        "explicit-match",
        "explicit-difference",
    ],
)
def test_full_qa_export_preserves_versions_values_and_match_result(
    qa_client, monkeypatch, tmp_path, version_case
):
    selection, base, target, mismatch = version_case
    qa_data, client = qa_client
    populate_blobs(client, (base, target))
    if mismatch:
        data = activity_frame("op")
        data.loc[0, "attendances"] += 1
        client.add(f"{target}/op/fyear=2024/dataset=RXX/0.parquet", data)
    monkeypatch.setattr(qa_data, "connect_to_container", lambda *_: client)
    monkeypatch.setattr(qa_data._stream, "BATCH_ROWS", 1)
    monkeypatch.setattr(
        qa_data, "datetime", SimpleNamespace(now=lambda: datetime(2026, 1, 1))
    )

    def latest(_client):
        assert "compare_version" not in selection and "target_version" not in selection
        return target

    monkeypatch.setattr(qa_data, "_latest_version", latest)
    matched = qa_data.run_qa_checks(
        **selection,
        output_dir=str(tmp_path),
        account_url="https://example.invalid",
        container_name="synthetic",
    )
    assert matched is not mismatch
    assert client.closed
    assert {path.name for path in tmp_path.iterdir()} == {
        f"2026-01-01_QA_{name}.csv"
        for name in (
            "ip",
            "op",
            "aae",
            "ip_mitigators",
            "op_mitigators",
            "aae_mitigators",
        )
    }
    ip = pd.read_csv(tmp_path / "2026-01-01_QA_ip.csv", index_col=["trust", "pod"])
    expected = pd.DataFrame(
        {
            f"{base}_admissions": [1],
            f"{base}_beddays": [4],
            f"{target}_admissions": [1],
            f"{target}_beddays": [4],
        },
        index=pd.MultiIndex.from_tuples([("RXX", "EL")], names=["trust", "pod"]),
    )
    pd.testing.assert_frame_equal(ip, expected)
    op = pd.read_csv(tmp_path / "2026-01-01_QA_op.csv")
    assert op[f"{base}_attendances"].tolist() == [30]
    assert op[f"{target}_attendances"].tolist() == [30 + mismatch]
    for name in ("op", "aae"):
        aggregate = (
            qa_data._stream.get_all_op_mitigators
            if name == "op"
            else qa_data._stream.get_all_ae_mitigators
        )
        data = activity_frame(name)
        data["dataset"] = "full"
        reference = aggregate(data)
        report = pd.read_csv(
            tmp_path / f"2026-01-01_QA_{name}_mitigators.csv",
            index_col=list(reference.index.names),
        )
        for column in reference:
            pd.testing.assert_series_equal(
                report[f"{column}_{base}"],
                reference[column],
                check_names=False,
                check_dtype=False,
            )
    rates = pd.read_csv(
        tmp_path / "2026-01-01_QA_ip_mitigators.csv", float_precision="round_trip"
    )
    assert rates[f"count_{base}"].tolist() == [1, 1]
    assert rates[f"sample_rate_{base}"].tolist() == [0.1 + 0.2, 0.1 + 0.2]


@pytest.mark.parametrize("name", ["ip", "op", "aae"])
def test_activity_missing_groups_zero_missing_datasets_blank(
    qa_data, blob_container, name
):
    client = blob_container
    base, target = "v6.0.0", "v6.2.0"
    data = activity_frame(name)
    client.add(f"{base}/{name}/fyear=2024/dataset=RXX/0.parquet", data)
    changed = data.copy()
    changed["pod"] = "NEW"
    client.add(f"{target}/{name}/fyear=2024/dataset=RXX/0.parquet", changed)
    client.add(f"{target}/{name}/fyear=2024/dataset=RZZ/0.parquet", changed)
    report, _, matches = qa_data._stream.activity(
        client, [base, target], 2024, name, getattr(qa_data, f"_aggregate_data_{name}")
    )
    assert not matches
    assert report.loc["RZZ"].filter(like=base).isna().all().all()
    shared = report.loc["RXX"]
    assert (shared.loc["NEW"].filter(like=base) == 0).all().all()
    assert (shared.drop(index="NEW").filter(like=target) == 0).all().all()


def test_split_files_and_batches_preserve_mitigator_eligibility_and_null_keys(
    qa_data, blob_container, monkeypatch
):
    monkeypatch.setattr(qa_data._stream, "BATCH_ROWS", 1)
    client = blob_container
    versions = ["v6.0.0", "v6.2.0"]
    data = pd.concat([activity_frame("op")] * 3, ignore_index=True)
    data.loc[1, "type"] = None
    data.loc[2, "pod"] = None
    for version in versions:
        for part, frame in enumerate([data.iloc[:3], data.iloc[3:]]):
            client.add(f"{version}/op/fyear=2024/dataset=RXX/{part}.parquet", frame)
    frame, national, matches = qa_data._stream.activity(
        client, versions, 2024, "op", qa_data._aggregate_data_op
    )
    assert matches
    expected = qa_data._aggregate_data_op(data, versions[0]).astype("Int64")
    pd.testing.assert_frame_equal(frame.loc["RXX"].filter(like=versions[0]), expected)
    data["dataset"] = "full"
    expected = qa_data._stream.get_all_op_mitigators(data)
    pd.testing.assert_frame_equal(national[versions[0]], expected, check_dtype=False)
    assert (
        national[versions[0]]["consultant_to_consultant_referrals_attendances"]
        .isna()
        .all()
    )


def test_ip_rate_sum_retains_raw_order_across_files_and_row_groups(
    qa_data, blob_container, monkeypatch
):
    monkeypatch.setattr(qa_data._stream, "BATCH_ROWS", 3)
    rates = [0.1, 0.2, 0.3, 0.4, 0.000001] * 103
    data = pd.DataFrame(
        {
            "strategy": ["a"] * len(rates),
            "rn": [float("nan")] + [1] * (len(rates) - 1),
            "sample_rate": rates,
        }
    )
    for part, frame in enumerate([data.iloc[:17], data.iloc[17:200], data.iloc[200:]]):
        blob_container.add(
            f"v6.0.0/ip_activity_avoidance_strategies/fyear=2024/{part}.parquet",
            frame,
            row_group_size=7,
        )
    actual = qa_data._stream.ip_strategies(
        blob_container, "v6.0.0", 2024, "ip_activity_avoidance_strategies"
    )
    expected = data.groupby("strategy").agg(
        count=("rn", "count"), sample_rate=("sample_rate", "sum")
    )
    pd.testing.assert_frame_equal(actual, expected)


def test_projection_skips_large_unused_column_and_reuses_footer(qa_data, blob_container):
    data = activity_frame("ip")
    # Deterministic, poorly compressible payload unrelated to QA.
    rng = Random(0)
    data["unused"] = [rng.randbytes(200_000) for _ in range(len(data))]
    client = blob_container
    name = "v6.0.0/ip/fyear=2024/dataset=RXX/0.parquet"
    client.add(name, data, row_group_size=1)
    blob = client.list_blobs(name_starts_with="v6.0.0/")[0]
    tables = list(qa_data._stream.batches(client, blob, ["pod", "rn", "speldur"]))
    assert pa.concat_tables(tables).column_names == ["pod", "rn", "speldur"]
    downloaded = sum(length for _, _, length in client.downloads)
    assert downloaded < blob.size // 2
    # No range fetched from Azure overlaps the cached footer or another range.
    ranges = sorted((offset, offset + length) for _, offset, length in client.downloads)
    assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))


def test_reader_seek_tail_cache_eof_and_closed_state(qa_data, blob_container):
    client = blob_container
    client.files["synthetic"] = b"0123456789"
    blob = client.list_blobs(name_starts_with="synthetic")[0]
    tail_start, overlap_start, cached_position, beyond_eof = 6, 4, 7, 20
    with qa_data._stream.BlobReader(client, blob) as stream:
        assert stream.seek(-4, os.SEEK_END) == tail_start
        assert stream.read() == b"6789"
        assert stream.seek(4) == overlap_start
        assert stream.read(6) == b"456789"
        assert stream.seek(-3, os.SEEK_CUR) == cached_position
        assert stream.read(0) == b""
        assert stream.tell() == cached_position
        assert stream.read(50) == b"789"
        assert stream.seek(20) == beyond_eof
        assert stream.read() == b""
        with pytest.raises(ValueError):
            stream.seek(-1)
        with pytest.raises(ValueError):
            stream.seek(0, 99)
    assert client.downloads == [("synthetic", 6, 4), ("synthetic", 4, 2)]
    with pytest.raises(ValueError):
        stream.read()


@pytest.mark.parametrize("failure", [ValueError("synthetic schema"), KeyboardInterrupt()])
def test_streams_close_on_schema_error_and_cancellation(
    qa_data, monkeypatch, blob_container, failure
):
    client = blob_container
    populate_blobs(client)
    blob = client.list_blobs(name_starts_with="v6.0.0/ip/")[0]
    readers = []
    original = qa_data._stream.BlobReader

    def reader(*args):
        stream = original(*args)
        readers.append(stream)
        return stream

    def fail(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(qa_data._stream, "BlobReader", reader)
    monkeypatch.setattr(client, "download_blob", fail)
    with pytest.raises(type(failure)):
        list(qa_data._stream.batches(client, blob, ["pod"]))
    assert readers and all(reader.closed for reader in readers)


def test_worker_failure_cancels_queue_without_starting_another_window(
    qa_data, monkeypatch
):
    calls = []
    original = qa_data._stream.ThreadPoolExecutor

    class RecordingPool(original):
        def map(self, fn, parts):
            calls.append(list(parts))
            return super().map(fn, calls[-1])

        def shutdown(self, *, wait, cancel_futures):
            assert wait and cancel_futures
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    def fail(_part):
        raise ValueError("synthetic worker failure")

    monkeypatch.setattr(qa_data._stream, "ThreadPoolExecutor", RecordingPool)
    monkeypatch.setattr(qa_data._stream, "WORKERS", 2)
    with pytest.raises(ValueError):
        list(qa_data._stream.process_files(list(range(20)), fail, "synthetic"))
    assert calls == [[0, 1, 2, 3]]


@pytest.mark.parametrize(
    "fault", ["missing-column", "bad-partition", "missing-data", "changed-etag"]
)
def test_invalid_storage_input_returns_error_and_closes_client(
    qa_client, monkeypatch, tmp_path, fault, caplog
):
    qa_data, client = qa_client
    populate_blobs(client)
    prefix = "v6.0.0/ip/fyear=2024/"
    name = prefix + "dataset=RXX/0.parquet"
    if fault == "missing-column":
        client.add(name, activity_frame("ip").drop(columns="speldur"))
    elif fault == "bad-partition":
        client.files[prefix + "invalid/0.parquet"] = client.files.pop(name)
    elif fault == "missing-data":
        del client.files[name]
    else:

        def modified(*_args, **_kwargs):
            raise ResourceModifiedError("synthetic-sensitive-record")

        monkeypatch.setattr(client, "download_blob", modified)
    monkeypatch.setattr(
        "sys.argv",
        [
            "nhpy.qa.data",
            "--base-version",
            "v6.0.0",
            "--target-version",
            "v6.2.0",
            "--output-dir",
            str(tmp_path),
            "--account-url",
            "https://example.invalid",
            "--container",
            "synthetic",
        ],
    )
    assert qa_data.main() == ExitCodes.EXCEPTION_CODE
    assert client.closed
    assert not list(tmp_path.iterdir())
    assert "synthetic-sensitive-record" not in caplog.text


@pytest.mark.parametrize("fault", ["existing", "race"])
def test_csv_exclusive_write_preserves_existing_files(
    qa_client, tmp_path, monkeypatch, fault
):
    qa_data, client = qa_client
    populate_blobs(client)
    monkeypatch.setattr(
        qa_data, "datetime", SimpleNamespace(now=lambda: datetime(2026, 1, 1))
    )
    path = tmp_path / "2026-01-01_QA_ip.csv"
    if fault == "existing":
        path.write_text("existing\n")
    else:
        activity = qa_data._stream.activity

        def race(*args):
            report = activity(*args)
            path.write_text("existing\n")
            return report

        monkeypatch.setattr(qa_data._stream, "activity", race)
    with pytest.raises(FileExistsError):
        qa_data.run_qa_checks(
            base_version="v6.0.0",
            target_version="v6.2.0",
            output_dir=str(tmp_path),
            account_url="https://example.invalid",
            container_name="synthetic",
        )
    assert path.read_text() == "existing\n"
    assert client.closed
    if fault == "existing":
        assert not client.downloads


def test_export_decimal_comparison_and_verification_detects_corruption(
    qa_data, tmp_path, monkeypatch
):
    frame = pd.DataFrame(
        {"v6.0.0_count": [2**60], "v6.2.0_count": [2**60 + 1]},
        index=pd.Index(["RXX"], name="trust"),
    )
    assert not qa_data._export(tmp_path / "exact.csv", frame, ["v6.0.0", "v6.2.0"])
    original = pd.read_csv

    def corrupted(*args, **kwargs):
        saved = original(*args, **kwargs)
        return pd.concat([saved, saved], ignore_index=True)

    monkeypatch.setattr(qa_data.pd, "read_csv", corrupted)
    with pytest.raises(ValueError, match="CSV structure changed"):
        qa_data._export(tmp_path / "corrupt.csv", frame, ["v6.0.0", "v6.2.0"])


@pytest.mark.parametrize(
    "change", ["op-mitigator", "aae-mitigator", "ip-rate", "coverage", "cancel"]
)
def test_real_cli_reports_review_and_cancellation(
    qa_client, monkeypatch, tmp_path, change
):
    qa_data, client = qa_client
    populate_blobs(client)
    if change == "op-mitigator":
        data = activity_frame("op")
        data["is_cons_cons_ref"] = True
        client.add("v6.2.0/op/fyear=2024/dataset=RXX/0.parquet", data)
    elif change == "aae-mitigator":
        data = activity_frame("aae")
        data["is_frequent_attender"] = True
        client.add("v6.2.0/aae/fyear=2024/dataset=RXX/0.parquet", data)
    elif change == "ip-rate":
        client.add(
            "v6.2.0/ip_activity_avoidance_strategies/fyear=2024/0.parquet",
            pd.DataFrame(
                {
                    "strategy": ["ip_activity_avoidance_strategies"],
                    "rn": [1],
                    "sample_rate": [0.4],
                }
            ),
        )
    elif change == "coverage":
        client.add("v6.2.0/ip/fyear=2024/dataset=RZZ/0.parquet", activity_frame("ip"))
    else:

        def cancelled(*_args, **_kwargs):
            raise KeyboardInterrupt

        monkeypatch.setattr(client, "download_blob", cancelled)
    monkeypatch.setattr(
        "sys.argv",
        [
            "nhpy.qa.data",
            "--base-version",
            "v6.0.0",
            "--target-version",
            "v6.2.0",
            "--output-dir",
            str(tmp_path),
            "--account-url",
            "https://example.invalid",
            "--container",
            "synthetic",
        ],
    )
    expected = ExitCodes.SIGINT_CODE if change == "cancel" else ExitCodes.ERROR_CODE
    assert qa_data.main() == expected
    assert client.closed
    if change.endswith("mitigator"):
        name = change.split("-")[0]
        frame = pd.read_csv(next(tmp_path.glob(f"*_QA_{name}.csv")))
        for column in frame.filter(like="v6.0.0_"):
            assert frame[column].equals(frame[column.replace("v6.0.0_", "v6.2.0_")])


def test_compaction_keeps_eligibility_and_null_keys(qa_data):
    data = pd.concat([activity_frame("op")] * 2, ignore_index=True)
    data.loc[[0, 2], "type"] = None
    actual = qa_data._stream.compact(pa.Table.from_pandas(data), "op")
    assert len(actual) == len(activity_frame("op"))
    null_type = actual.loc[actual["type"].isna()]
    assert null_type["attendances"].tolist() == [20]
    assert null_type["is_gp_ref"].tolist() == [True]
    assert null_type["has_procedures"].tolist() == [False]


def test_empty_parquet_still_checks_schema_and_yields_empty_batch(
    qa_data, blob_container
):
    client = blob_container
    name = "v6.0.0/ip/fyear=2024/dataset=RXX/0.parquet"
    client.add(name, activity_frame("ip").iloc[:0])
    blob = client.list_blobs(name_starts_with="v6.0.0/")[0]
    tables = list(qa_data._stream.batches(client, blob, ["pod", "rn", "speldur"]))
    assert len(tables) == 1 and tables[0].num_rows == 0
    with pytest.raises(ValueError, match="Required Parquet columns missing"):
        list(qa_data._stream.batches(client, blob, ["absent"]))


def test_disjoint_dataset_coverage_exports_one_sided_comparisons(qa_client, tmp_path):
    qa_data, client = qa_client
    populate_blobs(client)
    for name in list(client.files):
        if name.startswith("v6.2.0/") and "dataset=RXX" in name:
            client.files[name.replace("dataset=RXX", "dataset=RZZ")] = client.files.pop(
                name
            )
    assert not qa_data.run_qa_checks(
        base_version="v6.0.0",
        target_version="v6.2.0",
        output_dir=str(tmp_path),
        account_url="https://example.invalid",
        container_name="synthetic",
    )
    frame = pd.read_csv(next(tmp_path.glob("*_QA_ip.csv")), keep_default_na=False)
    assert set(frame.trust) == {"RXX", "RZZ"}
    assert frame.loc[frame.trust == "RXX", "v6.2.0_beddays"].item() == ""
    assert frame.loc[frame.trust == "RZZ", "v6.0.0_beddays"].item() == ""
