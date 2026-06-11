import numpy as np
from scipy import sparse

from spectralstore.compression import SpectralCompressionConfig, UnifiedSpectralCompressor


def _tiny_snapshots() -> list[sparse.csr_matrix]:
    dense = []
    base = np.asarray(
        [
            [0.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 2.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.3, 0.0, 0.0],
        ],
        dtype=float,
    )
    for t in range(3):
        snapshot = base.copy()
        snapshot[0, 1] += 0.1 * t
        snapshot[2, 3] = 0.2 * t
        dense.append(sparse.csr_matrix(snapshot))
    return dense


def test_unified_spectral_uses_dense_basis_streaming_residual_by_default() -> None:
    config = SpectralCompressionConfig(
        rank=2,
        residual_threshold_mode="quantile",
        residual_quantile=0.9,
        robust_iterations=1,
        random_seed=7,
    )
    store = UnifiedSpectralCompressor(config).fit_transform(_tiny_snapshots())
    diagnostics = store.threshold_diagnostics or {}

    assert diagnostics["algorithm"] == "unified_spectral_dense_basis_streaming_residual"
    assert diagnostics["residual_streaming_enabled"] is True
    assert diagnostics["mode3_sparse_enabled"] is False
    assert store.num_steps == 3
    assert store.num_nodes == 4


def test_unified_spectral_sparse_native_is_optional() -> None:
    config = SpectralCompressionConfig(
        rank=2,
        residual_threshold_mode="quantile",
        residual_quantile=0.9,
        robust_iterations=1,
        random_seed=7,
        sparse_native_enabled=True,
    )
    store = UnifiedSpectralCompressor(config).fit_transform(_tiny_snapshots())
    diagnostics = store.threshold_diagnostics or {}

    assert diagnostics["algorithm"] == "unified_spectral_sparse_streaming"
    assert diagnostics["mode3_sparse_enabled"] is True
    assert store.num_steps == 3
    assert store.num_nodes == 4
