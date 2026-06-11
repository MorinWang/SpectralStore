"""Dataset loading utilities."""

from spectralstore.data_loader.bitcoin import (
    TemporalGraphDataset,
    load_bitcoin_alpha,
    load_bitcoin_otc,
)
from spectralstore.data_loader.ogb import (
    load_ogbl_collab,
    temporal_graph_from_ogbl_collab_graph,
)
from spectralstore.data_loader.synthetic import (
    inject_sparse_corruption,
    SyntheticTemporalGraph,
    make_low_rank_temporal_graph,
    make_synthetic_spiked,
    make_synthetic_attack,
    make_temporal_sbm,
    make_temporal_correlated_sbm,
    make_theory_regime_sbm,
)
from spectralstore.data_loader.temporal_edges import (
    TemporalEdgeListConfig,
    load_enron_temporal_edges,
    load_temporal_edge_list,
)

__all__ = [
    "SyntheticTemporalGraph",
    "TemporalGraphDataset",
    "TemporalEdgeListConfig",
    "load_bitcoin_alpha",
    "load_bitcoin_otc",
    "load_enron_temporal_edges",
    "load_ogbl_collab",
    "load_temporal_edge_list",
    "inject_sparse_corruption",
    "make_low_rank_temporal_graph",
    "make_synthetic_spiked",
    "make_synthetic_attack",
    "make_temporal_sbm",
    "make_temporal_correlated_sbm",
    "make_theory_regime_sbm",
    "temporal_graph_from_ogbl_collab_graph",
]
