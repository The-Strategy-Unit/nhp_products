"""Bounded, projected Parquet reads for release data QA (no local data cache)."""

import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import RawIOBase
from itertools import batched

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from azure.core import MatchConditions
from tqdm.auto import tqdm

from nhpy.config import EmptyContainerError
from nhpy.process_data import get_all_ae_mitigators, get_all_op_mitigators
from nhpy.utils import get_logger

WORKERS = 4
BATCH_ROWS = 65_536
COLUMNS = {
    "ip": ["pod", "rn", "speldur"],
    "op": [
        "pod",
        "type",
        "attendances",
        "tele_attendances",
        "has_procedures",
        "is_first",
        "is_cons_cons_ref",
        "is_gp_ref",
    ],
    "aae": [
        "pod",
        "group",
        "arrivals",
        "hsagrp",
        "is_discharged_no_treatment",
        "is_frequent_attender",
        "is_left_before_treatment",
        "is_low_cost_referred_or_discharged",
    ],
}
MEASURES = {"op": ["attendances", "tele_attendances"], "aae": ["arrivals"]}
STRATEGIES = ("ip_activity_avoidance_strategies", "ip_efficiencies_strategies")
logger = get_logger()


class BlobReader(RawIOBase):
    """Serve Arrow's seekable range reads, pinning every request to a blob ETag."""

    def __init__(self, client, blob):
        """Keep the blob metadata used to bound and condition every range read."""
        super().__init__()
        self.client = client
        self.blob = blob
        self.pos = 0
        self.tail = b""

    def readable(self):
        """Advertise byte-reading support to Arrow and other stream consumers."""
        return True

    def seekable(self):
        """Advertise random access so Arrow can read Parquet footers and columns."""
        return True

    def tell(self):
        """Return the byte offset used by the next read."""
        return self.pos

    def seek(self, offset, whence=os.SEEK_SET):
        """Move the read position without downloading data; reject negative offsets."""
        self._checkClosed()
        origins = {os.SEEK_SET: 0, os.SEEK_CUR: self.pos, os.SEEK_END: self.blob.size}
        if whence not in origins or origins[whence] + offset < 0:
            raise ValueError("Invalid Parquet offset")
        self.pos = origins[whence] + offset
        return self.pos

    def read(self, size=-1):
        """Read from the current offset, reusing cached bytes at the blob's end."""
        self._checkClosed()
        start = self.pos
        end = self.blob.size if size < 0 else min(start + size, self.blob.size)
        if start >= end:
            return b""
        # Arrow first reads the footer (up to 64 KiB). Reuse it for column chunks
        # that overlap it; small blobs are then downloaded only once.
        cached = self.blob.size - len(self.tail)
        data = b""
        if start < min(end, cached):
            data = self.client.download_blob(
                self.blob.name,
                offset=start,
                length=min(end, cached) - start,
                etag=self.blob.etag,
                match_condition=MatchConditions.IfNotModified,
            ).readall()
            if len(data) != min(end, cached) - start:
                raise ValueError("Incomplete Parquet range read")
        if end > cached:
            data += self.tail[max(0, start - cached) : end - cached]
        if end == self.blob.size and not self.tail:
            self.tail = data
        self.pos += len(data)
        return data


def batches(client, blob, columns):
    """Project required columns and prefetch at most one row group at a time."""
    with (
        BlobReader(client, blob) as stream,
        pq.ParquetFile(stream, pre_buffer=True) as file,
    ):
        if not set(columns).issubset(file.schema_arrow.names):
            raise ValueError("Required Parquet columns missing")
        if file.metadata.num_rows == 0:
            yield file.read(columns=columns)
            return
        for group in range(file.num_row_groups):
            for batch in file.iter_batches(
                columns=columns,
                row_groups=[group],
                batch_size=BATCH_ROWS,
                use_threads=False,
            ):
                yield pa.Table.from_batches([batch])


def list_parts(client, version, name, year):
    """List Parquet parts in stable name order, rejecting an empty selection."""
    prefix = f"{version}/{name}/fyear={year}/"
    parts = sorted(
        (
            blob
            for blob in client.list_blobs(name_starts_with=prefix)
            if blob.name.endswith(".parquet")
        ),
        key=lambda blob: blob.name,
    )
    if not parts:
        raise EmptyContainerError(container_name=client.container_name, path=prefix)
    return parts


def process_files(parts, process, label):
    """Bound queued work on Python 3.12+, including when a worker fails."""
    pool = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        with tqdm(desc=label, total=len(parts), unit="file") as bar:
            for window in batched(parts, 2 * WORKERS):
                for result in pool.map(process, window):
                    bar.update()
                    yield result
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def compact(table, name):
    """Combine additive counts while preserving grouping keys and eligibility flags."""
    # Counts are additive. Keep every key and eligibility flag, including nulls,
    # so activity and mitigator rules receive the same eligible totals.
    if name in MEASURES and len(table):
        values = MEASURES[name]
        keys = [column for column in table.column_names if column not in values]
        table = (
            table.group_by(keys, use_threads=False)
            .aggregate([(column, "sum") for column in values])
            .rename_columns(keys + values)
        )
    return table.to_pandas(use_threads=False)


def sum_groups(frames):
    """Combine grouped totals, keeping measures with no eligible values missing."""
    if len(frames) == 1:
        return frames[0]
    joined = pd.concat(frames)
    # A measure with no eligible OP rows must remain blank rather than become zero.
    return joined.groupby(level=joined.index.names, observed=True).sum(min_count=1)


def coverage(name, versions, datasets):
    """Log dataset coverage counts and return whether the two selections match."""
    base, target = versions
    shared = datasets[base] & datasets[target]
    removed = datasets[base] - datasets[target]
    added = datasets[target] - datasets[base]
    # Keep provider identifiers in the comparison files, not application logs.
    logger.info(
        "%s dataset coverage: %s=%d, %s=%d, shared=%d, added=%d, removed=%d",
        name.upper(),
        base,
        len(datasets[base]),
        target,
        len(datasets[target]),
        len(shared),
        len(added),
        len(removed),
    )
    return not (added or removed)


def _dataset(blob, prefix):
    """Extract the dataset identifier and reject malformed partition paths."""
    relative = blob.name.removeprefix(prefix)
    folder, separator, filename = relative.partition("/")
    trust = folder.removeprefix("dataset=")
    if not separator or not filename or not folder.startswith("dataset=") or not trust:
        raise ValueError("Invalid dataset partition")
    return trust


def activity(client, versions, year, name, aggregate):
    """Read each file once for both activity and national mitigator counts."""
    mitigate = {"op": get_all_op_mitigators, "aae": get_all_ae_mitigators}.get(name)
    totals = {}
    national = {}
    for version in versions:
        prefix = f"{version}/{name}/fyear={year}/"
        parts = list_parts(client, version, name, year)
        # Reject malformed partitions before starting downloads.
        for blob in parts:
            _dataset(blob, prefix)

        def process(blob):
            """Reduce one file to activity and mitigator totals without retaining rows."""
            rows = []
            counts = []
            for table in batches(client, blob, COLUMNS[name]):
                data = compact(table, name)
                rows = [sum_groups(rows + [aggregate(data, version)])]
                if mitigate:
                    data["dataset"] = "full"
                    counts = [sum_groups(counts + [mitigate(data)])]
            return _dataset(blob, prefix), rows[0], counts

        providers = defaultdict(list)
        measures = []
        for trust, rows, counts in process_files(parts, process, f"{version} {name}"):
            providers[trust].append(rows)
            if counts:
                measures = [sum_groups(measures + counts)]
        totals[version] = {trust: sum_groups(rows) for trust, rows in providers.items()}
        if mitigate:
            national[version] = measures[0]

    datasets = {version: set(totals[version]) for version in versions}
    coverage_matches = coverage(name, versions, datasets)
    frames = {}
    for trust in sorted(set.union(*datasets.values())):
        parts = [
            totals[version][trust] for version in versions if trust in totals[version]
        ]
        # Fill missing groups only within present datasets. Missing entire datasets
        # remain blank when the per-provider comparisons are concatenated below.
        frames[trust] = pd.concat(parts, axis=1).fillna(0).astype("Int64")
    return pd.concat(frames, names=["trust"]), national, coverage_matches


def ip_strategies(client, version, year, name):
    """Use one ordered pandas sum per strategy to avoid rounding false positives."""
    parts = list_parts(client, version, name, year)

    def process(blob):
        """Keep strategy codes, identifier validity and rates in their original order."""
        rows = []
        for table in batches(client, blob, ["strategy", "rn", "sample_rate"]):
            missing = table["rn"].is_null(nan_is_null=True)
            rows.append(
                pa.table(
                    {
                        "strategy": table["strategy"].dictionary_encode(),
                        "rn": pc.call_function("invert", [missing]),
                        "sample_rate": table["sample_rate"],
                    }
                )
            )
        return rows

    # Preserve original rate order and identifier validity. Arrow chunks concatenate
    # without copying raw rows; only these three compact columns are retained.
    chunks = [
        chunk
        for rows in process_files(parts, process, f"{version} {name}")
        for chunk in rows
    ]
    data = pa.concat_tables(chunks, promote_options="permissive").to_pandas()
    del chunks
    totals = data.groupby("strategy", observed=True).agg(
        count=("rn", "sum"), sample_rate=("sample_rate", "sum")
    )
    totals.index = totals.index.astype(totals.index.categories.dtype)
    return totals.sort_index()


def compare_mitigators(national, versions):
    """Outer-join version totals, preserving missing groups and labelling each side."""
    base, target = versions
    return national[base].merge(
        national[target],
        left_index=True,
        right_index=True,
        how="outer",
        suffixes=(f"_{base}", f"_{target}"),
    )
