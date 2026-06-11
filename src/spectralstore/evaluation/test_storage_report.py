import numpy as np
from scipy import sparse

from spectralstore.compression import FactorizedTemporalStore
from spectralstore.evaluation import storage_report


def test_storage_report_separates_core_index_and_total_serving_bytes() -> None:
    snapshots = [
        sparse.csr_matrix(
            np.asarray(
                [
                    [0.0, 1.0],
                    [2.0, 0.0],
                ]
            )
        )
    ]
    store = FactorizedTemporalStore(
        left=np.ones((2, 1), dtype=float),
        right=np.ones((2, 1), dtype=float),
        temporal=np.ones((1, 1), dtype=float),
        lambdas=np.ones(1, dtype=float),
    )

    report = storage_report(
        store,
        snapshots,
        factor_dtype_bytes=4,
        serving_index_bytes=17,
        serving_index_kind="unit_test_index",
    )

    assert report["core_store_bytes"] == (
        report["core_factor_bytes"]
        + report["core_residual_bytes"]
        + report["core_metadata_bytes"]
    )
    assert report["serving_index_kind"] == "unit_test_index"
    assert report["serving_index_bytes"] == 17
    assert report["total_serving_bytes"] == report["core_store_bytes"] + 17
    assert report["total_vs_raw_sparse_ratio"] == (
        report["total_serving_bytes"] / report["raw_sparse_bytes"]
    )
    assert report["compressed_bytes"] == report["core_store_bytes"]
    assert report["compressed_vs_raw_sparse_ratio"] == report["core_vs_raw_sparse_ratio"]
