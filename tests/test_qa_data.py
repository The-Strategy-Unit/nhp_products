"""Offline regression checks for data QA aggregation and version comparisons."""

from datetime import datetime
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from nhpy.config import EmptyContainerError


@pytest.fixture
def qa_data():
    # Importing this legacy module normally loads .env. Do not read it in tests.
    source = Path(__file__).resolve().parents[1] / "nhpy/qa/data.py"
    spec = spec_from_file_location("qa_data_under_test", source)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    with patch("nhpy.utils._load_dotenv_file"):
        spec.loader.exec_module(module)
    return module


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


@pytest.mark.parametrize("activity_type", ["ip", "op", "aae"])
def test_activity_comparison_retains_totals_outer_join_and_integer_fill(
    qa_data, monkeypatch, activity_type
):
    versions = ["dev", "v6.1.0"]
    if activity_type == "ip":
        aggregate = qa_data._aggregate_data_ip
        dev = pd.DataFrame({"pod": ["EL", "EL"], "rn": [1, 2], "speldur": [0, 2]})
        old = pd.DataFrame({"pod": ["EL", "NE"], "rn": [3, 4], "speldur": [4, 1]})
        columns = ["dev_admissions", "dev_beddays", "v6.1.0_admissions", "v6.1.0_beddays"]
        values = [[2, 4, 1, 5], [0, 0, 1, 2]]
        index = pd.MultiIndex.from_tuples(
            [("RXX", "EL"), ("RXX", "NE")], names=["trust", "pod"]
        )
    elif activity_type == "op":
        aggregate = qa_data._aggregate_data_op
        dev = pd.DataFrame(
            {"pod": ["EL", "EL"], "attendances": [10, 20], "tele_attendances": [1, 2]}
        )
        old = pd.DataFrame(
            {"pod": ["EL", "NE"], "attendances": [25, 5], "tele_attendances": [4, 1]}
        )
        columns = [
            "dev_attendances",
            "dev_tele_attendances",
            "v6.1.0_attendances",
            "v6.1.0_tele_attendances",
        ]
        values = [[30, 3, 25, 4], [0, 0, 5, 1]]
        index = pd.MultiIndex.from_tuples(
            [("RXX", "EL"), ("RXX", "NE")], names=["trust", "pod"]
        )
    else:
        aggregate = qa_data._aggregate_data_aae
        dev = pd.DataFrame(
            {"pod": ["AAE", "AAE"], "group": ["adult", "adult"], "arrivals": [10, 20]}
        )
        old = pd.DataFrame(
            {"pod": ["AAE", "AAE"], "group": ["adult", "child"], "arrivals": [25, 5]}
        )
        columns = ["dev_arrivals", "v6.1.0_arrivals"]
        values = [[30, 25], [0, 5]]
        index = pd.MultiIndex.from_tuples(
            [("RXX", "AAE", "adult"), ("RXX", "AAE", "child")],
            names=["trust", "pod", "group"],
        )
    originals = [dev.copy(deep=True), old.copy(deep=True)]
    calls = []
    monkeypatch.setattr(
        qa_data,
        "_list_datasets",
        lambda _client, version, *_args: (
            ["RXX"] if version == "dev" else pytest.fail("Dataset selection changed")
        ),
    )

    def read(_client, prefix):
        calls.append(prefix)
        return dev if prefix.startswith("dev/") else old

    monkeypatch.setattr(qa_data, "_read_partition", read)
    actual = qa_data._compare_activity(object(), versions, 2024, activity_type, aggregate)
    pd.testing.assert_frame_equal(
        actual, pd.DataFrame(values, columns=columns, index=index)
    )
    assert calls == [
        f"{version}/{activity_type}/fyear=2024/dataset=RXX/" for version in versions
    ]
    pd.testing.assert_frame_equal(dev, originals[0])
    pd.testing.assert_frame_equal(old, originals[1])


def test_single_version_keeps_fractional_values_and_multiple_trusts(qa_data, monkeypatch):
    monkeypatch.setattr(qa_data, "_list_datasets", lambda *_args: ["RXX", "RYY"])
    monkeypatch.setattr(
        qa_data,
        "_read_partition",
        lambda *_args: pd.DataFrame(
            {"pod": ["EL"], "attendances": [1.5], "tele_attendances": [0.5]}
        ),
    )
    actual = qa_data._compare_activity(
        object(), ["dev"], 2024, "op", qa_data._aggregate_data_op
    )
    index = pd.MultiIndex.from_tuples(
        [("RXX", "EL"), ("RYY", "EL")], names=["trust", "pod"]
    )
    expected = pd.DataFrame(
        {"dev_attendances": [1.5, 1.5], "dev_tele_attendances": [0.5, 0.5]}, index=index
    )
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("activity_type", ["op", "aae"])
def test_mitigator_comparison_keeps_last_version_names_and_outer_values(
    qa_data, monkeypatch, activity_type
):
    calls = []
    dev = pd.DataFrame(
        {"shared": [10], "dev_only": [3]}, index=pd.Index(["a"], name="group")
    )
    old = pd.DataFrame(
        {"shared": [20], "release_only": [4]}, index=pd.Index(["b"], name="group")
    )

    def read(_client, prefix):
        calls.append(prefix)
        return pd.DataFrame({"role": ["dev" if prefix.startswith("dev/") else "old"]})

    def mitigators(frame):
        assert frame["dataset"].eq("full").all()
        return dev if frame["role"].iat[0] == "dev" else old

    monkeypatch.setattr(qa_data, "_read_partition", read)
    name = "get_all_op_mitigators" if activity_type == "op" else "get_all_ae_mitigators"
    monkeypatch.setattr(qa_data, name, mitigators)
    compare = (
        qa_data._compare_op_mitigators
        if activity_type == "op"
        else qa_data._compare_aae_mitigators
    )
    actual, names = compare(object(), ["dev", "v6.1.0"], 2024)
    index = pd.Index(["a", "b"], name="group")
    expected = pd.DataFrame(
        {
            "shared_dev": [10.0, float("nan")],
            "dev_only": [3.0, float("nan")],
            "shared_v6.1.0": [float("nan"), 20.0],
            "release_only": [float("nan"), 4.0],
        },
        index=index,
    )
    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_index_equal(names, pd.Index(["shared", "release_only"]))
    assert calls == [
        f"{version}/{activity_type}/fyear=2024/" for version in ("dev", "v6.1.0")
    ]


def test_comparison_match_result_and_warning_are_preserved(qa_data, caplog):
    assert qa_data._check_columns_match(
        pd.DataFrame({"dev": [1], "old": [1]}), "dev", "old", "synthetic"
    )
    assert not qa_data._check_columns_match(
        pd.DataFrame({"dev": [1], "old": [2]}), "dev", "old", "synthetic"
    )
    assert "Mismatch found in synthetic" in caplog.text


@pytest.mark.parametrize("mismatch", [False, True])
def test_full_qa_export_preserves_files_columns_and_match_result(
    qa_data, monkeypatch, tmp_path, mismatch
):
    client = object()
    reads = []
    monkeypatch.setattr(qa_data, "connect_to_container", lambda *_args: client)
    monkeypatch.setattr(
        qa_data, "datetime", SimpleNamespace(now=lambda: datetime(2026, 1, 1))
    )
    monkeypatch.setattr(qa_data, "_list_datasets", lambda *_args: ["RXX"])

    def read(actual_client, prefix):
        assert actual_client is client
        reads.append(prefix)
        if "/ip/fyear=" in prefix and "dataset=" in prefix:
            return pd.DataFrame({"pod": ["EL"], "rn": [1], "speldur": [2]})
        if "/op/fyear=" in prefix and "dataset=" in prefix:
            changed = mismatch and prefix.startswith("v6.1.0/")
            return pd.DataFrame(
                {"pod": ["EL"], "attendances": [10 + changed], "tele_attendances": [1]}
            )
        if "/aae/fyear=" in prefix and "dataset=" in prefix:
            return pd.DataFrame({"pod": ["AAE"], "group": ["adult"], "arrivals": [20]})
        if "ip_activity_avoidance_strategies" in prefix:
            return pd.DataFrame(
                {"strategy": ["avoidance"], "rn": [1], "sample_rate": [0.5]}
            )
        if "ip_efficiencies_strategies" in prefix:
            return pd.DataFrame(
                {"strategy": ["efficiency"], "rn": [1], "sample_rate": [0.25]}
            )
        return pd.DataFrame({"strategy": ["synthetic"]})

    def mitigators(frame):
        assert frame["dataset"].eq("full").all()
        return pd.DataFrame({"synthetic": [3]}, index=pd.Index(["all"], name="group"))

    monkeypatch.setattr(qa_data, "_read_partition", read)
    monkeypatch.setattr(qa_data, "get_all_op_mitigators", mitigators)
    monkeypatch.setattr(qa_data, "get_all_ae_mitigators", mitigators)
    matched = qa_data.run_qa_checks(
        compare_version="v6.1.0",
        output_dir=str(tmp_path),
        account_url="https://example.invalid",
        container_name="synthetic",
    )
    assert matched is not mismatch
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
    assert len(reads) == len(set(reads))
    ip = pd.read_csv(tmp_path / "2026-01-01_QA_ip.csv", index_col=["trust", "pod"])
    expected = pd.DataFrame(
        {
            "dev_admissions": [1],
            "dev_beddays": [3],
            "v6.1.0_admissions": [1],
            "v6.1.0_beddays": [3],
        },
        index=pd.MultiIndex.from_tuples([("RXX", "EL")], names=["trust", "pod"]),
    )
    pd.testing.assert_frame_equal(ip, expected)
    op = pd.read_csv(tmp_path / "2026-01-01_QA_op.csv")
    assert op["dev_attendances"].tolist() == [10]
    assert op["v6.1.0_attendances"].tolist() == [10 + mismatch]
