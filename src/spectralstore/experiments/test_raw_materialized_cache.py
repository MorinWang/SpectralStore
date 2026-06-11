from __future__ import annotations

import numpy as np
from scipy import sparse

from scripts.exp3.run_query_benchmark import (
    build_raw_materialized_topk_cache,
    raw_top_neighbor_sparse,
)


def test_raw_materialized_topk_cache_matches_sparse_scan_for_k_within_cache() -> None:
    snapshots = [
        sparse.csr_matrix(
            np.asarray(
                [
                    [0.0, 0.9, 0.2, 0.0],
                    [0.1, 0.0, 0.5, 0.4],
                    [0.8, 0.3, 0.0, 0.7],
                    [0.0, 0.6, 0.2, 0.0],
                ],
                dtype=np.float32,
            )
        ),
        sparse.csr_matrix(
            np.asarray(
                [
                    [0.0, 0.1, 0.7, 0.2],
                    [0.4, 0.0, 0.0, 0.8],
                    [0.3, 0.9, 0.0, 0.5],
                    [0.6, 0.2, 0.1, 0.0],
                ],
                dtype=np.float32,
            )
        ),
    ]
    cache = build_raw_materialized_topk_cache(snapshots, top_l=3)

    assert cache.nbytes == cache.indices.nbytes + cache.scores.nbytes
    assert cache.indices.dtype == np.int32
    assert cache.scores.dtype == np.float32
    for t, snapshot in enumerate(snapshots):
        for u in range(snapshot.shape[0]):
            for k in (1, 2, 3):
                assert cache.search(u, t, k) == raw_top_neighbor_sparse(snapshot, u, k)
