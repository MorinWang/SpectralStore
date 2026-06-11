"""Generic temporal edge-list loaders for real-world graph datasets."""

from __future__ import annotations

import csv
import gzip
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from spectralstore.data_loader.bitcoin import TemporalGraphDataset


@dataclass(frozen=True)
class TemporalEdgeListConfig:
    """Parsing options for timestamped edge-list datasets."""

    dataset_name: str
    path: str | Path
    source_col: int | str = 0
    target_col: int | str = 1
    timestamp_col: int | str = 2
    weight_col: int | str | None = None
    delimiter: str = ","
    has_header: bool = True
    comment_prefix: str | None = "#"
    timestamp_unit: str = "auto"
    time_granularity: str = "month"
    max_nodes: int | None = 3000
    directed: bool = True
    normalize_weights: bool = False


def load_temporal_edge_list(config: TemporalEdgeListConfig) -> TemporalGraphDataset:
    """Load a timestamped edge list into fixed-node temporal CSR snapshots.

    The input can be CSV/TSV/plain text or ``.gz``. Node ids may be strings.
    Timestamps may be numeric Unix timestamps or ISO-like date strings.
    """

    degree = Counter[Any]()
    edge_count = 0
    max_abs_weight = 1.0
    for source, target, _time_bin, weight in _iter_temporal_rows(config):
        degree[source] += 1
        degree[target] += 1
        max_abs_weight = max(max_abs_weight, abs(float(weight)))
        edge_count += 1

    if edge_count == 0:
        raise ValueError(f"no temporal edges loaded from {config.path}")

    node_ids = [
        node
        for node, _count in degree.most_common(
            config.max_nodes if config.max_nodes is not None else len(degree)
        )
    ]
    node_to_idx = {node: idx for idx, node in enumerate(node_ids)}

    bucketed: dict[str, list[tuple[int, int, float]]] = {}
    weight_scale = max_abs_weight if config.normalize_weights else 1.0

    for source, target, time_bin, weight in _iter_temporal_rows(config):
        if source not in node_to_idx or target not in node_to_idx:
            continue
        source_idx = node_to_idx[source]
        target_idx = node_to_idx[target]
        value = float(weight) / weight_scale
        bucketed.setdefault(time_bin, []).append((source_idx, target_idx, value))
        if not config.directed and source_idx != target_idx:
            bucketed.setdefault(time_bin, []).append((target_idx, source_idx, value))

    time_bins = sorted(bucketed)
    if not time_bins:
        raise ValueError(
            f"no temporal edges remain after max_nodes filtering for {config.dataset_name}"
        )

    shape = (len(node_ids), len(node_ids))
    snapshots: list[sparse.csr_matrix] = []
    for time_bin in time_bins:
        entries = bucketed[time_bin]
        row = np.fromiter((edge[0] for edge in entries), dtype=int)
        col = np.fromiter((edge[1] for edge in entries), dtype=int)
        data = np.fromiter((edge[2] for edge in entries), dtype=float)
        snapshots.append(sparse.coo_matrix((data, (row, col)), shape=shape).tocsr())

    return TemporalGraphDataset(
        name=config.dataset_name,
        snapshots=snapshots,
        node_ids=node_ids,
        time_bins=time_bins,
    )


def load_enron_temporal_edges(
    path: str | Path,
    *,
    max_nodes: int | None = 3000,
    time_granularity: str = "month",
) -> TemporalGraphDataset:
    """Load preprocessed Enron email temporal edges.

    Expected columns: ``source,target,timestamp[,weight]``.
    """

    return load_temporal_edge_list(
        TemporalEdgeListConfig(
            dataset_name="enron_temporal",
            path=path,
            source_col="source",
            target_col="target",
            timestamp_col="timestamp",
            weight_col="weight",
            delimiter=",",
            has_header=True,
            timestamp_unit="auto",
            time_granularity=time_granularity,
            max_nodes=max_nodes,
            directed=True,
            normalize_weights=True,
        )
    )


def _read_temporal_rows(
    config: TemporalEdgeListConfig,
) -> list[tuple[Any, Any, str, float]]:
    return list(_iter_temporal_rows(config))


def _iter_temporal_rows(
    config: TemporalEdgeListConfig,
):
    path = Path(config.path)
    if not path.exists():
        raise FileNotFoundError(f"temporal edge-list file not found: {path}")

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as handle:
        if config.has_header:
            reader: Any = _dict_reader_with_auto_delimiter(handle, config.delimiter)
        elif config.delimiter == " ":
            reader = (
                line.strip().split()
                for line in handle
                if line.strip()
            )
        else:
            reader = csv.reader(handle, delimiter=config.delimiter, skipinitialspace=True)
        for raw in reader:
            if _is_empty_or_comment(raw, config.comment_prefix):
                continue
            source = _get_value(raw, config.source_col)
            target = _get_value(raw, config.target_col)
            timestamp = _get_value(raw, config.timestamp_col)
            weight = _get_optional_float(raw, config.weight_col, default=1.0)
            time_bin = _time_bin(
                str(timestamp),
                unit=config.timestamp_unit,
                granularity=config.time_granularity,
            )
            yield source, target, time_bin, float(weight)


def _dict_reader_with_auto_delimiter(handle: Any, delimiter: str) -> csv.DictReader:
    sample = handle.read(4096)
    handle.seek(0)
    selected = delimiter
    if delimiter in {"auto", ""}:
        try:
            selected = csv.Sniffer().sniff(sample, delimiters=",\t ").delimiter
        except csv.Error:
            selected = ","
    elif delimiter == "\t" and sample and "\t" not in sample.splitlines()[0]:
        try:
            selected = csv.Sniffer().sniff(sample, delimiters=",\t").delimiter
        except csv.Error:
            selected = ","
    return csv.DictReader(handle, delimiter=selected)


def _get_value(row: Any, column: int | str) -> Any:
    if isinstance(row, dict):
        if isinstance(column, int):
            values = list(row.values())
            return values[column]
        return row[str(column)]
    if isinstance(column, str):
        raise ValueError("string columns require has_header=true")
    return row[int(column)]


def _get_optional_float(row: Any, column: int | str | None, *, default: float) -> float:
    if column is None:
        return float(default)
    try:
        value = _get_value(row, column)
    except (KeyError, IndexError):
        return float(default)
    if value in {"", None}:
        return float(default)
    return float(value)


def _is_empty_or_comment(row: Any, comment_prefix: str | None) -> bool:
    if isinstance(row, dict):
        return False
    if not row:
        return True
    if len(row) == 1 and row[0] == "":
        return True
    return bool(comment_prefix and str(row[0]).startswith(comment_prefix))


def _time_bin(value: str, *, unit: str, granularity: str) -> str:
    dt = _parse_datetime(value, unit=unit)
    if granularity == "year":
        return f"{dt.year:04d}"
    if granularity == "month":
        return f"{dt.year:04d}-{dt.month:02d}"
    if granularity == "week":
        year, week, _weekday = dt.isocalendar()
        return f"{year:04d}-W{week:02d}"
    if granularity == "day":
        return f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}"
    raise ValueError(f"unsupported time_granularity: {granularity}")


def _parse_datetime(value: str, *, unit: str) -> datetime:
    text = value.strip()
    if unit in {"unix_seconds", "unix_milliseconds"}:
        scale = 1000.0 if unit == "unix_milliseconds" else 1.0
        return datetime.fromtimestamp(float(text) / scale, timezone.utc)
    if unit == "year":
        return datetime(int(float(text)), 1, 1, tzinfo=timezone.utc)
    if unit == "iso":
        return _parse_iso_datetime(text)
    if unit != "auto":
        raise ValueError(f"unsupported timestamp_unit: {unit}")

    try:
        numeric = float(text)
    except ValueError:
        return _parse_iso_datetime(text)
    if 1000 <= numeric <= 9999 and numeric.is_integer():
        return datetime(int(numeric), 1, 1, tzinfo=timezone.utc)
    if numeric > 10_000_000_000:
        return datetime.fromtimestamp(numeric / 1000.0, timezone.utc)
    return datetime.fromtimestamp(numeric, timezone.utc)


def _parse_iso_datetime(value: str) -> datetime:
    normalized = value.strip().replace("Z", "+00:00")
    if " " in normalized and "T" not in normalized:
        normalized = normalized.replace(" ", "T", 1)
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        for fmt in (
            "%Y-%m",
            "%Y/%m",
            "%Y-%m-%d",
            "%Y/%m/%d",
            "%Y-%m-%d %H:%M",
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M",
            "%Y/%m/%d %H:%M:%S",
            "%Y-%m-%dT%H:%M",
            "%Y-%m-%dT%H:%M:%S",
        ):
            try:
                dt = datetime.strptime(value.strip(), fmt)
                break
            except ValueError:
                continue
        else:
            raise
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)
