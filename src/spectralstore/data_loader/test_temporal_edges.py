import csv

from spectralstore.data_loader.temporal_edges import (
    _parse_iso_datetime,
    _time_bin,
    load_enron_temporal_edges,
)


def test_parse_iso_datetime_accepts_year_month_strings() -> None:
    dt = _parse_iso_datetime("2001-10")

    assert dt.year == 2001
    assert dt.month == 10
    assert dt.day == 1


def test_time_bin_accepts_partial_month_timestamps() -> None:
    assert _time_bin("2001-10", unit="auto", granularity="month") == "2001-10"
    assert _time_bin("2001/11", unit="iso", granularity="month") == "2001-11"


def test_load_enron_temporal_edges_accepts_month_level_timestamps(tmp_path) -> None:
    path = tmp_path / "enron_temporal_edges.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "target", "timestamp", "weight"])
        writer.writeheader()
        writer.writerow({"source": "a", "target": "b", "timestamp": "2001-10", "weight": 1.0})
        writer.writerow({"source": "b", "target": "c", "timestamp": "2001-10-15", "weight": 2.0})
        writer.writerow({"source": "c", "target": "a", "timestamp": "2001/11", "weight": 3.0})

    dataset = load_enron_temporal_edges(path, max_nodes=None, time_granularity="month")

    assert dataset.name == "enron_temporal"
    assert dataset.time_bins == ["2001-10", "2001-11"]
    assert len(dataset.snapshots) == 2
    assert dataset.snapshots[0].shape == (3, 3)
