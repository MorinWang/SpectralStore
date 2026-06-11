import numpy as np
from scipy import sparse

from spectralstore.compression import FactorizedTemporalStore, TemporalCOOResidualStore
from spectralstore.index import (
    CommunityInvertedIndex,
    ExactMIPSIndex,
    ExternalANNMIPSIndex,
    IVFProductQuantizedMIPSIndex,
    ProductQuantizedMIPSIndex,
    RandomProjectionANNMIPSIndex,
    TemporalTrendIndex,
)
from spectralstore.query_engine import QueryEngine


def test_index_residual_rerank_matches_scan_with_temporal_coo_residuals() -> None:
    left = np.asarray(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.2, 0.1],
            [0.1, 0.3],
        ]
    )
    right = np.asarray(
        [
            [0.0, 0.0],
            [0.4, 0.2],
            [0.3, 0.1],
            [0.2, 0.4],
        ]
    )
    temporal = np.ones((1, 2), dtype=float)
    lambdas = np.ones(2, dtype=float)
    residuals = TemporalCOOResidualStore.from_csr_residuals(
        (
            sparse.csr_matrix(
                (
                    np.asarray([5.0, 2.0]),
                    (
                        np.asarray([0, 0]),
                        np.asarray([2, 3]),
                    ),
                ),
                shape=(4, 4),
            ),
        )
    )
    store = FactorizedTemporalStore(
        left=left,
        right=right,
        temporal=temporal,
        lambdas=lambdas,
        residuals=residuals,
    )
    engine = QueryEngine(store, residual_rerank_multiplier=3)
    engine.build_exact_top_neighbor_index()

    scan = engine.top_neighbor(0, 0, 2, include_residual=True, use_index=False)
    indexed = engine.top_neighbor(0, 0, 2, include_residual=True, use_index=True)

    assert indexed == scan
    assert [node for node, _score in indexed] == [2, 3]


def test_exact_index_batch_matches_scalar_exact_index() -> None:
    left = np.asarray(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.4, 0.2],
            [0.1, 0.5],
        ]
    )
    right = np.asarray(
        [
            [0.0, 0.1],
            [0.5, 0.0],
            [0.2, 0.4],
            [0.3, 0.3],
        ]
    )
    store = FactorizedTemporalStore(
        left=left,
        right=right,
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
    )
    engine = QueryEngine(store)
    engine.build_exact_top_neighbor_index()
    queries = [(0, 0, 2), (1, 0, 2), (2, 1, 3), (3, 1, 2)]

    scalar = [
        engine.top_neighbor(u, t, k, include_residual=False, use_index=True)
        for u, t, k in queries
    ]
    batch = engine.top_neighbor_exact_index_batch(queries)

    assert batch == scalar


def test_materialized_index_batch_matches_exact_index_when_top_l_is_large_enough() -> None:
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
    )
    engine = QueryEngine(store)
    materialized = engine.build_materialized_top_neighbor_index(top_l=3)
    queries = [(0, 0, 2), (1, 0, 2), (2, 1, 3), (3, 1, 2)]

    exact = engine.top_neighbor_exact_index_batch(queries)
    indexed = engine.top_neighbor_materialized_index_batch(queries)

    assert [[node for node, _score in result] for result in indexed] == [
        [node for node, _score in result] for result in exact
    ]
    for indexed_result, exact_result in zip(indexed, exact):
        np.testing.assert_allclose(
            [score for _node, score in indexed_result],
            [score for _node, score in exact_result],
            rtol=1e-6,
        )
    assert materialized.nbytes == materialized.indices.nbytes + materialized.scores.nbytes


def test_materialized_index_npz_roundtrip(tmp_path) -> None:
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
    )
    engine = QueryEngine(store)
    materialized = engine.build_materialized_top_neighbor_index(top_l=3)
    path = tmp_path / "materialized_topk.npz"

    materialized.save_npz(path)
    loaded = type(materialized).load_npz(path)

    np.testing.assert_array_equal(loaded.indices, materialized.indices)
    np.testing.assert_allclose(loaded.scores, materialized.scores)
    assert loaded.top_l == materialized.top_l
    assert loaded.nbytes == materialized.nbytes
    assert loaded.search(0, 0, 2) == materialized.search(0, 0, 2)


def test_exact_index_npz_roundtrip(tmp_path) -> None:
    right = np.asarray(
        [
            [0.0, 0.1],
            [0.5, 0.0],
            [0.2, 0.4],
            [0.3, 0.3],
        ]
    )
    index = ExactMIPSIndex.from_right_embeddings(right)
    path = tmp_path / "exact_mips.npz"

    index.save_npz(path)
    loaded = ExactMIPSIndex.load_npz(path)

    np.testing.assert_allclose(loaded.right_embeddings, index.right_embeddings)
    assert loaded.nbytes == index.nbytes
    assert loaded.search(np.asarray([1.0, 2.0]), 3, exclude=0) == index.search(
        np.asarray([1.0, 2.0]),
        3,
        exclude=0,
    )


def test_ann_index_npz_roundtrip(tmp_path) -> None:
    right = np.asarray(
        [
            [0.0, 0.1],
            [0.5, 0.0],
            [0.2, 0.4],
            [0.3, 0.3],
        ]
    )
    index = RandomProjectionANNMIPSIndex.from_right_embeddings(
        right,
        projection_dim=1,
        candidate_multiplier=3,
        random_seed=7,
    )
    path = tmp_path / "ann_mips.npz"

    index.save_npz(path)
    loaded = RandomProjectionANNMIPSIndex.load_npz(path)

    np.testing.assert_allclose(loaded.right_embeddings, index.right_embeddings)
    np.testing.assert_allclose(loaded.projection_matrix, index.projection_matrix)
    np.testing.assert_allclose(
        loaded.projected_right_embeddings,
        index.projected_right_embeddings,
    )
    assert loaded.candidate_multiplier == index.candidate_multiplier
    assert loaded.nbytes == index.nbytes
    assert loaded.search(np.asarray([1.0, 2.0]), 3, exclude=0) == index.search(
        np.asarray([1.0, 2.0]),
        3,
        exclude=0,
    )


def test_pq_index_npz_roundtrip(tmp_path) -> None:
    right = np.asarray(
        [
            [0.0, 0.1],
            [0.5, 0.0],
            [0.2, 0.4],
            [0.3, 0.3],
        ]
    )
    index = ProductQuantizedMIPSIndex.from_right_embeddings(
        right,
        num_subspaces=2,
        codewords_per_subspace=2,
        candidate_multiplier=3,
        random_seed=7,
    )
    path = tmp_path / "pq_mips.npz"

    index.save_npz(path)
    loaded = ProductQuantizedMIPSIndex.load_npz(path)

    assert loaded.candidate_multiplier == index.candidate_multiplier
    assert loaded.num_subspaces == index.num_subspaces
    assert loaded.nbytes == index.nbytes
    np.testing.assert_array_equal(loaded.codes, index.codes)
    np.testing.assert_array_equal(loaded.subspace_splits, index.subspace_splits)
    for loaded_codebook, codebook in zip(loaded.codebooks, index.codebooks):
        np.testing.assert_allclose(loaded_codebook, codebook)
    assert loaded.search(np.asarray([1.0, 2.0]), 2, exclude=0) == index.search(
        np.asarray([1.0, 2.0]),
        2,
        exclude=0,
    )
    assert loaded.batch_search(
        np.asarray([[1.0, 2.0], [0.5, 1.0]]),
        2,
        exclude=np.asarray([0, 1]),
    ) == [
        loaded.search(np.asarray([1.0, 2.0]), 2, exclude=0),
        loaded.search(np.asarray([0.5, 1.0]), 2, exclude=1),
    ]
    assert loaded.batch_candidate_search(
        np.asarray([[1.0, 2.0]]),
        2,
        exclude=np.asarray([0]),
    ) == [loaded.candidate_search(np.asarray([1.0, 2.0]), 2, exclude=0)]


def test_ivfpq_index_npz_roundtrip(tmp_path) -> None:
    right = np.asarray(
        [
            [0.0, 0.1],
            [0.5, 0.0],
            [0.2, 0.4],
            [0.3, 0.3],
            [0.6, 0.2],
            [0.1, 0.7],
        ]
    )
    index = IVFProductQuantizedMIPSIndex.from_right_embeddings(
        right,
        nlist=3,
        nprobe=2,
        num_subspaces=2,
        codewords_per_subspace=2,
        candidate_multiplier=3,
        random_seed=7,
    )
    path = tmp_path / "ivfpq_mips.npz"

    index.save_npz(path)
    loaded = IVFProductQuantizedMIPSIndex.load_npz(path)

    assert loaded.nlist == index.nlist
    assert loaded.nprobe == index.nprobe
    assert loaded.candidate_multiplier == index.candidate_multiplier
    assert loaded.num_subspaces == index.num_subspaces
    assert loaded.nbytes == index.nbytes
    assert len(loaded.probed_lists(np.asarray([1.0, 2.0]))) <= loaded.nprobe
    np.testing.assert_array_equal(loaded.assignments, index.assignments)
    np.testing.assert_array_equal(loaded.list_offsets, index.list_offsets)
    np.testing.assert_array_equal(loaded.list_indices, index.list_indices)
    np.testing.assert_array_equal(loaded.codes, index.codes)
    np.testing.assert_array_equal(loaded.subspace_splits, index.subspace_splits)
    np.testing.assert_allclose(loaded.coarse_centroids, index.coarse_centroids)
    for loaded_codebook, codebook in zip(loaded.codebooks, index.codebooks):
        np.testing.assert_allclose(loaded_codebook, codebook)
    assert loaded.search(np.asarray([1.0, 2.0]), 2, exclude=0) == index.search(
        np.asarray([1.0, 2.0]),
        2,
        exclude=0,
    )


def test_external_ann_numpy_backend_npz_roundtrip(tmp_path) -> None:
    right = np.asarray(
        [
            [0.0, 0.1],
            [0.5, 0.0],
            [0.2, 0.4],
            [0.3, 0.3],
        ],
        dtype=np.float32,
    )
    index = ExternalANNMIPSIndex.from_right_embeddings(
        right,
        backend="numpy",
        candidate_multiplier=3,
    )
    path = tmp_path / "external_ann_mips.npz"

    index.save_npz(path)
    loaded = ExternalANNMIPSIndex.load_npz(path)

    assert "numpy" in ExternalANNMIPSIndex.available_backends()
    assert loaded.backend == "numpy"
    assert loaded.candidate_multiplier == index.candidate_multiplier
    assert loaded.index_kind == "external_ann_numpy"
    assert loaded.nbytes == index.nbytes
    np.testing.assert_allclose(loaded.right_embeddings, index.right_embeddings)
    assert loaded.search(np.asarray([1.0, 2.0]), 2, exclude=0) == index.search(
        np.asarray([1.0, 2.0]),
        2,
        exclude=0,
    )
    assert loaded.batch_search(
        np.asarray([[1.0, 2.0], [0.5, 1.0]]),
        2,
        exclude=np.asarray([0, 1]),
    ) == [
        loaded.search(np.asarray([1.0, 2.0]), 2, exclude=0),
        loaded.search(np.asarray([0.5, 1.0]), 2, exclude=1),
    ]
    assert loaded.batch_candidate_search(
        np.asarray([[1.0, 2.0]]),
        2,
        exclude=np.asarray([0]),
    ) == [loaded.candidate_search(np.asarray([1.0, 2.0]), 2, exclude=0)]


def test_external_ann_backend_metadata_and_storage_estimates() -> None:
    right = np.asarray(
        [
            [0.0, 0.1, 0.2, 0.3],
            [0.5, 0.0, 0.1, 0.2],
            [0.2, 0.4, 0.2, 0.1],
            [0.3, 0.3, 0.3, 0.0],
        ],
        dtype=np.float32,
    )
    index = ExternalANNMIPSIndex.from_right_embeddings(
        right,
        backend="numpy",
        candidate_multiplier=3,
        nlist=2,
        nprobe=1,
        num_subspaces=2,
    )

    assert index.nbytes >= right.nbytes
    assert index.artifact_nbytes >= right.nbytes
    assert index.backend_description == {
        "backend": "numpy",
        "index_kind": "external_ann_numpy",
        "num_vectors": 4,
        "dim": 4,
        "candidate_multiplier": 3,
        "index_params": {"nlist": 2, "nprobe": 1, "num_subspaces": 2},
        "native_nbytes_estimate": index.nbytes,
        "artifact_nbytes_estimate": index.artifact_nbytes,
    }


def test_external_ann_hnsw_batch_failure_falls_back_to_exact_numpy() -> None:
    class BrokenHNSWIndex:
        def set_ef(self, _value: int) -> None:
            return None

        def knn_query(self, _queries: np.ndarray, *, k: int):
            raise RuntimeError(
                "Cannot return the results in a contiguous 2D array. "
                "Probably ef or M is too small"
            )

    right = np.asarray(
        [
            [0.0, 0.1],
            [0.5, 0.0],
            [0.2, 0.4],
            [0.3, 0.3],
        ],
        dtype=np.float32,
    )
    index = ExternalANNMIPSIndex(
        right_embeddings=right,
        backend="hnswlib_ip",
        candidate_multiplier=3,
        index_params={"ef_search": 2},
    )
    index._native_index = BrokenHNSWIndex()

    labels, scores = index._native_batch_search(np.asarray([[1.0, 2.0]], dtype=np.float32), 3)

    np.testing.assert_array_equal(labels, np.asarray([[2, 3, 1]]))
    np.testing.assert_allclose(scores, np.asarray([[1.0, 0.9, 0.5]]), rtol=1e-6)


def test_external_ann_auto_requires_real_backend_when_unavailable() -> None:
    if set(ExternalANNMIPSIndex.available_backends()) != {"numpy"}:
        return
    right = np.asarray([[0.0, 0.1], [0.5, 0.0]], dtype=np.float32)

    try:
        ExternalANNMIPSIndex.from_right_embeddings(right, backend="auto")
    except ImportError as exc:
        assert "Install faiss-cpu or hnswlib" in str(exc)
    else:  # pragma: no cover - defensive branch
        raise AssertionError("auto backend should fail when no external ANN library is installed")


def test_query_engine_can_reuse_loaded_indexes(tmp_path) -> None:
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
    )
    builder = QueryEngine(store)
    exact = builder.build_exact_top_neighbor_index()
    materialized = builder.build_materialized_top_neighbor_index(top_l=3)
    exact_path = tmp_path / "exact_mips.npz"
    materialized_path = tmp_path / "materialized_topk.npz"
    exact.save_npz(exact_path)
    materialized.save_npz(materialized_path)

    engine = QueryEngine(store)
    engine.attach_exact_top_neighbor_index(ExactMIPSIndex.load_npz(exact_path))
    engine.attach_materialized_top_neighbor_index(
        type(materialized).load_npz(materialized_path)
    )

    query = (0, 0, 2)
    assert engine.top_neighbor_exact_index_batch([query]) == builder.top_neighbor_exact_index_batch(
        [query]
    )
    assert engine.top_neighbor_semantic(*query, semantics="background").path == (
        "materialized_index"
    )
    assert engine.top_neighbor_semantic(*query, semantics="background").neighbors == (
        builder.top_neighbor_semantic(*query, semantics="background").neighbors
    )


def test_query_engine_saves_and_loads_q2_index_artifacts(tmp_path) -> None:
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
    )
    builder = QueryEngine(store)
    builder.build_exact_top_neighbor_index()
    builder.build_materialized_top_neighbor_index(top_l=3)
    builder.build_ann_top_neighbor_index(
        projection_dim=1,
        candidate_multiplier=3,
        random_seed=7,
    )
    builder.build_pq_top_neighbor_index(
        num_subspaces=2,
        codewords_per_subspace=2,
        candidate_multiplier=3,
        random_seed=7,
    )
    builder.build_ivfpq_top_neighbor_index(
        nlist=2,
        nprobe=1,
        num_subspaces=2,
        codewords_per_subspace=2,
        candidate_multiplier=3,
        random_seed=7,
    )
    builder.build_external_ann_top_neighbor_index(
        backend="numpy",
        candidate_multiplier=3,
    )
    artifact_dir = tmp_path / "q2_indexes"

    manifest = builder.save_top_neighbor_indexes(artifact_dir)
    engine = QueryEngine(store)
    loaded_manifest = engine.load_top_neighbor_indexes(artifact_dir)

    assert manifest == loaded_manifest
    assert sorted(manifest["indexes"]) == [
        "ann_mips",
        "exact_mips",
        "external_ann_mips",
        "ivfpq_mips",
        "materialized_topk",
        "pq_mips",
    ]
    query = (0, 0, 2)
    assert engine.top_neighbor_exact_index_batch([query]) == builder.top_neighbor_exact_index_batch(
        [query]
    )
    assert engine.top_neighbor_materialized_index_batch([query]) == (
        builder.top_neighbor_materialized_index_batch([query])
    )
    assert engine.top_neighbor_ann_index_batch([query]) == builder.top_neighbor_ann_index_batch(
        [query]
    )
    assert engine.top_neighbor_pq_index_batch([query]) == builder.top_neighbor_pq_index_batch(
        [query]
    )
    assert engine.top_neighbor_ivfpq_index_batch([query]) == (
        builder.top_neighbor_ivfpq_index_batch([query])
    )
    assert engine.top_neighbor_external_ann_index_batch([query]) == (
        builder.top_neighbor_external_ann_index_batch([query])
    )


def test_community_inverted_index_membership_roundtrip(tmp_path) -> None:
    labels = np.asarray(
        [
            [0, 1, 0, 1],
            [1, 1, 0, 0],
        ],
        dtype=np.int32,
    )
    index = CommunityInvertedIndex.from_labels(labels)
    path = tmp_path / "community_inverted.npz"

    index.save_npz(path)
    loaded = CommunityInvertedIndex.load_npz(path)

    np.testing.assert_array_equal(loaded.labels_by_time, labels)
    np.testing.assert_array_equal(loaded.communities_by_time, np.asarray([0, 1]))
    assert loaded.offsets.shape == (2, 3)
    assert loaded.nodes_for(0, 0).tolist() == [0, 2]
    assert loaded.labels(0) == [0, 1, 0, 1]
    assert loaded.communities(1) == [0, 1]
    assert loaded.nodes(0, 0) == [0, 2]
    assert loaded.nodes(1, 1) == [0, 1]
    assert loaded.node_community(1, 3) == 0
    assert loaded.nbytes == (
        loaded.labels_by_time.nbytes
        + loaded.communities_by_time.nbytes
        + loaded.offsets.nbytes
        + loaded.posting_nodes.nbytes
    )


def test_temporal_trend_index_matches_factor_trend_roundtrip(tmp_path) -> None:
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0], [2.0, 0.25]]),
        lambdas=np.asarray([1.0, 2.0]),
    )
    index = TemporalTrendIndex.from_store(store, fanout=2)
    path = tmp_path / "temporal_trend.npz"

    index.save_npz(path)
    loaded = TemporalTrendIndex.load_npz(path)

    expected = [
        store.link_score(0, 2, t, include_residual=False)
        for t in range(store.num_steps)
    ]
    np.testing.assert_allclose(loaded.trend(0, 2, 0, 2), expected)
    np.testing.assert_allclose(
        loaded.bplus_tree.range_values(1, 2),
        loaded.temporal_weights[1:3],
    )
    assert loaded.bplus_tree.leaf_keys.shape[0] == 2
    assert loaded.bplus_tree.fanout == 2
    assert loaded.nbytes == index.nbytes


def test_query_engine_uses_community_and_temporal_indexes() -> None:
    residuals = TemporalCOOResidualStore.from_csr_residuals(
        (
            sparse.csr_matrix(
                (
                    np.asarray([4.0, 3.0]),
                    (
                        np.asarray([0, 1]),
                        np.asarray([3, 2]),
                    ),
                ),
                shape=(4, 4),
            ),
            sparse.csr_matrix((4, 4)),
        )
    )
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
        residuals=residuals,
    )
    labels = np.asarray([[0, 1, 0, 1], [1, 1, 0, 0]], dtype=np.int32)
    engine = QueryEngine(
        store,
        community_index=CommunityInvertedIndex.from_labels(labels),
    )
    engine.build_temporal_trend_index()

    assert engine.community_cached(0) == [0, 1, 0, 1]
    assert engine.community_members(0, 0) == [0, 2]
    assert engine.node_community(1, 3) == 0

    factor_expected = [
        store.link_score(0, 3, t, include_residual=False)
        for t in range(store.num_steps)
    ]
    residual_expected = [
        store.link_score(0, 3, t, include_residual=True)
        for t in range(store.num_steps)
    ]
    np.testing.assert_allclose(
        engine.temporal_trend(0, 3, 0, 1, include_residual=False),
        factor_expected,
    )
    np.testing.assert_allclose(
        engine.temporal_trend(0, 3, 0, 1, include_residual=True),
        residual_expected,
    )


def test_query_engine_saves_and_loads_all_query_index_artifacts(tmp_path) -> None:
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
    )
    labels = np.asarray([[0, 1, 0, 1], [1, 1, 0, 0]], dtype=np.int32)
    builder = QueryEngine(store)
    builder.build_exact_top_neighbor_index()
    builder.attach_community_index(CommunityInvertedIndex.from_labels(labels))
    builder.build_temporal_trend_index()
    artifact_dir = tmp_path / "query_indexes"

    manifest = builder.save_query_indexes(artifact_dir)
    engine = QueryEngine(store)
    loaded_manifest = engine.load_query_indexes(artifact_dir)

    assert manifest == loaded_manifest
    assert sorted(manifest["indexes"]) == [
        "community_inverted",
        "exact_mips",
        "temporal_trend",
    ]
    assert engine.community_members(0, 0) == [0, 2]
    assert engine.top_neighbor_exact_index_batch([(0, 0, 2)]) == (
        builder.top_neighbor_exact_index_batch([(0, 0, 2)])
    )
    np.testing.assert_allclose(
        engine.temporal_trend(0, 2, 0, 1, include_residual=False),
        builder.temporal_trend(0, 2, 0, 1, include_residual=False),
    )


def test_ann_index_batch_matches_scalar_ann_index() -> None:
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
    )
    engine = QueryEngine(store)
    engine.build_ann_top_neighbor_index(projection_dim=1, candidate_multiplier=3, random_seed=7)
    queries = [(0, 0, 2), (1, 0, 2), (2, 1, 3), (3, 1, 2)]

    scalar = [
        engine.top_neighbor(
            u,
            t,
            k,
            include_residual=False,
            use_index=True,
            index_mode="ann",
        )
        for u, t, k in queries
    ]
    batch = engine.top_neighbor_ann_index_batch(queries)

    assert batch == scalar


def test_pq_index_batch_matches_scalar_pq_index() -> None:
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
    )
    engine = QueryEngine(store)
    engine.build_pq_top_neighbor_index(
        num_subspaces=2,
        codewords_per_subspace=2,
        candidate_multiplier=3,
        random_seed=7,
    )
    queries = [(0, 0, 2), (1, 0, 2), (2, 1, 3), (3, 1, 2)]

    scalar = [
        engine.top_neighbor(
            u,
            t,
            k,
            include_residual=False,
            use_index=True,
            index_mode="pq",
        )
        for u, t, k in queries
    ]
    batch = engine.top_neighbor_pq_index_batch(queries)

    assert batch == scalar


def test_ivfpq_index_batch_matches_scalar_ivfpq_index() -> None:
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
    )
    engine = QueryEngine(store)
    engine.build_ivfpq_top_neighbor_index(
        nlist=2,
        nprobe=1,
        num_subspaces=2,
        codewords_per_subspace=2,
        candidate_multiplier=3,
        random_seed=7,
    )
    queries = [(0, 0, 2), (1, 0, 2), (2, 1, 3), (3, 1, 2)]

    scalar = [
        engine.top_neighbor(
            u,
            t,
            k,
            include_residual=False,
            use_index=True,
            index_mode="ivfpq",
        )
        for u, t, k in queries
    ]
    batch = engine.top_neighbor_ivfpq_index_batch(queries)

    assert batch == scalar


def test_ivfpq_residual_rerank_batch_matches_scalar_ivfpq_rerank() -> None:
    residuals = TemporalCOOResidualStore.from_csr_residuals(
        (
            sparse.csr_matrix(
                (
                    np.asarray([4.0, 3.0, 2.0]),
                    (
                        np.asarray([0, 1, 2]),
                        np.asarray([3, 2, 1]),
                    ),
                ),
                shape=(4, 4),
            ),
            sparse.csr_matrix(
                (
                    np.asarray([5.0, 1.5]),
                    (
                        np.asarray([3, 0]),
                        np.asarray([1, 2]),
                    ),
                ),
                shape=(4, 4),
            ),
        )
    )
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
        residuals=residuals,
    )
    engine = QueryEngine(store, residual_rerank_multiplier=3)
    engine.build_ivfpq_top_neighbor_index(
        nlist=2,
        nprobe=2,
        num_subspaces=2,
        codewords_per_subspace=2,
        candidate_multiplier=3,
        random_seed=7,
    )
    queries = [(0, 0, 2), (1, 0, 2), (2, 1, 3), (3, 1, 2)]

    scalar = [
        engine.top_neighbor(
            u,
            t,
            k,
            include_residual=True,
            use_index=True,
            index_mode="ivfpq",
        )
        for u, t, k in queries
    ]
    batch = engine.top_neighbor_ivfpq_index_residual_rerank_batch(queries)

    assert batch == scalar


def test_external_ann_index_batch_matches_scalar_external_ann_index() -> None:
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
    )
    engine = QueryEngine(store)
    engine.build_external_ann_top_neighbor_index(backend="numpy", candidate_multiplier=3)
    queries = [(0, 0, 2), (1, 0, 2), (2, 1, 3), (3, 1, 2)]

    scalar = [
        engine.top_neighbor(
            u,
            t,
            k,
            include_residual=False,
            use_index=True,
            index_mode="external_ann",
        )
        for u, t, k in queries
    ]
    batch = engine.top_neighbor_external_ann_index_batch(queries)

    assert batch == scalar


def test_external_ann_residual_rerank_batch_matches_scalar_external_ann_rerank() -> None:
    residuals = TemporalCOOResidualStore.from_csr_residuals(
        (
            sparse.csr_matrix(
                (
                    np.asarray([4.0, 3.0, 2.0]),
                    (
                        np.asarray([0, 1, 2]),
                        np.asarray([3, 2, 1]),
                    ),
                ),
                shape=(4, 4),
            ),
            sparse.csr_matrix(
                (
                    np.asarray([5.0, 1.5]),
                    (
                        np.asarray([3, 0]),
                        np.asarray([1, 2]),
                    ),
                ),
                shape=(4, 4),
            ),
        )
    )
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
        residuals=residuals,
    )
    engine = QueryEngine(store, residual_rerank_multiplier=3)
    engine.build_external_ann_top_neighbor_index(backend="numpy", candidate_multiplier=3)
    queries = [(0, 0, 2), (1, 0, 2), (2, 1, 3), (3, 1, 2)]

    scalar = [
        engine.top_neighbor(
            u,
            t,
            k,
            include_residual=True,
            use_index=True,
            index_mode="external_ann",
        )
        for u, t, k in queries
    ]
    batch = engine.top_neighbor_external_ann_index_residual_rerank_batch(queries)

    assert batch == scalar


def test_exact_index_residual_rerank_batch_matches_scan() -> None:
    residuals = TemporalCOOResidualStore.from_csr_residuals(
        (
            sparse.csr_matrix(
                (
                    np.asarray([4.0, 3.0, 2.0]),
                    (
                        np.asarray([0, 1, 2]),
                        np.asarray([3, 2, 1]),
                    ),
                ),
                shape=(4, 4),
            ),
            sparse.csr_matrix(
                (
                    np.asarray([5.0, 1.5]),
                    (
                        np.asarray([3, 0]),
                        np.asarray([1, 2]),
                    ),
                ),
                shape=(4, 4),
            ),
        )
    )
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
        residuals=residuals,
    )
    engine = QueryEngine(store, residual_rerank_multiplier=3)
    engine.build_exact_top_neighbor_index()
    queries = [(0, 0, 2), (1, 0, 2), (2, 1, 3), (3, 1, 2)]

    scan = [
        engine.top_neighbor(u, t, k, include_residual=True, use_index=False)
        for u, t, k in queries
    ]
    batch = engine.top_neighbor_exact_index_residual_rerank_batch(queries)

    assert batch == scan


def test_top_neighbor_semantic_routes_background_to_materialized_index() -> None:
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0], [0.5, 2.0]]),
        lambdas=np.asarray([1.0, 2.0]),
    )
    engine = QueryEngine(store)
    engine.build_materialized_top_neighbor_index(top_l=3)

    plan = engine.top_neighbor_semantic(0, 0, 2, semantics="background")
    exact = engine.top_neighbor_exact_index_batch([(0, 0, 2)])[0]

    assert plan.path == "materialized_index"
    assert [node for node, _score in plan.neighbors] == [
        node for node, _score in exact
    ]
    np.testing.assert_allclose(
        [score for _node, score in plan.neighbors],
        [score for _node, score in exact],
        rtol=1e-6,
    )


def test_top_neighbor_semantic_routes_observed_event_to_exact_residual_rerank() -> None:
    residuals = TemporalCOOResidualStore.from_csr_residuals(
        (
            sparse.csr_matrix(
                (
                    np.asarray([4.0, 3.0, 2.0]),
                    (
                        np.asarray([0, 1, 2]),
                        np.asarray([3, 2, 1]),
                    ),
                ),
                shape=(4, 4),
            ),
        )
    )
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0]]),
        lambdas=np.asarray([1.0, 2.0]),
        residuals=residuals,
    )
    engine = QueryEngine(store, residual_rerank_multiplier=3)
    engine.build_exact_top_neighbor_index()

    plan = engine.top_neighbor_semantic(0, 0, 2, semantics="observed_event")
    scan = engine.top_neighbor(0, 0, 2, include_residual=True, use_index=False)

    assert plan.path == "exact_index_residual_rerank"
    assert plan.neighbors == scan


def test_top_neighbor_scan_uses_row_scores_matching_dense_snapshot() -> None:
    residuals = TemporalCOOResidualStore.from_csr_residuals(
        (
            sparse.csr_matrix(
                (
                    np.asarray([4.0, 3.0]),
                    (
                        np.asarray([0, 1]),
                        np.asarray([3, 2]),
                    ),
                ),
                shape=(4, 4),
            ),
        )
    )
    store = FactorizedTemporalStore(
        left=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.4, 0.2],
                [0.1, 0.5],
            ]
        ),
        right=np.asarray(
            [
                [0.0, 0.1],
                [0.5, 0.0],
                [0.2, 0.4],
                [0.3, 0.3],
            ]
        ),
        temporal=np.asarray([[1.0, 1.0]]),
        lambdas=np.asarray([1.0, 2.0]),
        residuals=residuals,
    )
    engine = QueryEngine(store)

    for include_residual in [False, True]:
        dense_scores = store.dense_snapshot(0, include_residual=include_residual)[0].copy()
        dense_scores[0] = -np.inf
        expected_idx = np.argpartition(-dense_scores, 1)[:2]
        expected_idx = expected_idx[np.argsort(-dense_scores[expected_idx])]
        expected = [(int(idx), float(dense_scores[idx])) for idx in expected_idx]

        actual = engine.top_neighbor(
            0,
            0,
            2,
            include_residual=include_residual,
            use_index=False,
        )

        assert actual == expected
