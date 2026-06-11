"""Compression primitives for SpectralStore."""

from spectralstore.compression.factorized_store import (
    FactorizedTemporalStore,
    TemporalCOOResidualStore,
)
from spectralstore.compression.spectral import (
    BPTFCompressor,
    CostcoCPCompressor,
    CPALSCompressor,
    DirectSVDCompressor,
    NMFCompressor,
    RPCASVDCompressor,
    SpectralCompressionConfig,
    SpectralSparsificationCompressor,
    SSumMCompressor,
    SWeGCompressor,
    SymDirectedCompressor,
    SymmetricSVDCompressor,
    TCMCompressor,
    TensorUnfoldingSVDCompressor,
    TuckerHOSVDCompressor,
    UnifiedSpectralCompressor,
)

from spectralstore.compression.registry import (
    COMPRESSOR_REGISTRY,
    PROTOTYPE_COMPRESSORS,
    available_compressors,
    create_compressor,
    spectral_config_from_mapping,
)

__all__ = [
    "BPTFCompressor",
    "COMPRESSOR_REGISTRY",
    "CostcoCPCompressor",
    "CPALSCompressor",
    "DirectSVDCompressor",
    "FactorizedTemporalStore",
    "NMFCompressor",
    "PROTOTYPE_COMPRESSORS",
    "RPCASVDCompressor",
    "SpectralCompressionConfig",
    "SpectralSparsificationCompressor",
    "SSumMCompressor",
    "SWeGCompressor",
    "SymDirectedCompressor",
    "SymmetricSVDCompressor",
    "TCMCompressor",
    "TemporalCOOResidualStore",
    "TensorUnfoldingSVDCompressor",
    "TuckerHOSVDCompressor",
    "UnifiedSpectralCompressor",
    "available_compressors",
    "create_compressor",
    "spectral_config_from_mapping",
]
