"""Index lifecycle helpers for :mod:`spectralstore.query_engine`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np

from spectralstore.compression import FactorizedTemporalStore
from spectralstore.index import (
    CommunityInvertedIndex,
    ExactMIPSIndex,
    ExternalANNMIPSIndex,
    IVFProductQuantizedMIPSIndex,
    MaterializedTopKIndex,
    ProductQuantizedMIPSIndex,
    RandomProjectionANNMIPSIndex,
    TemporalTrendIndex,
)

Q2_INDEX_MANIFEST_SCHEMA_VERSION = 1


@dataclass
class QueryIndexManager:
    """Own build/attach/persist operations for Q2/Q3/Q4 query indexes."""

    store: FactorizedTemporalStore
    top_neighbor_index: ExactMIPSIndex | None = None
    ann_top_neighbor_index: RandomProjectionANNMIPSIndex | None = None
    pq_top_neighbor_index: ProductQuantizedMIPSIndex | None = None
    ivfpq_top_neighbor_index: IVFProductQuantizedMIPSIndex | None = None
    external_ann_top_neighbor_index: ExternalANNMIPSIndex | None = None
    materialized_top_neighbor_index: MaterializedTopKIndex | None = None
    community_index: CommunityInvertedIndex | None = None
    temporal_trend_index: TemporalTrendIndex | None = None

    def build_exact_top_neighbor_index(self) -> ExactMIPSIndex:
        self.top_neighbor_index = ExactMIPSIndex.from_store(self.store)
        return self.top_neighbor_index

    def build_ann_top_neighbor_index(
        self,
        *,
        projection_dim: int | None = None,
        candidate_multiplier: int = 4,
        random_seed: int = 0,
    ) -> RandomProjectionANNMIPSIndex:
        self.ann_top_neighbor_index = RandomProjectionANNMIPSIndex.from_store(
            self.store,
            projection_dim=projection_dim,
            candidate_multiplier=candidate_multiplier,
            random_seed=random_seed,
        )
        return self.ann_top_neighbor_index

    def build_pq_top_neighbor_index(
        self,
        *,
        num_subspaces: int = 2,
        codewords_per_subspace: int = 16,
        candidate_multiplier: int = 4,
        random_seed: int = 0,
    ) -> ProductQuantizedMIPSIndex:
        self.pq_top_neighbor_index = ProductQuantizedMIPSIndex.from_store(
            self.store,
            num_subspaces=num_subspaces,
            codewords_per_subspace=codewords_per_subspace,
            candidate_multiplier=candidate_multiplier,
            random_seed=random_seed,
        )
        return self.pq_top_neighbor_index

    def build_ivfpq_top_neighbor_index(
        self,
        *,
        nlist: int = 32,
        nprobe: int = 4,
        num_subspaces: int = 2,
        codewords_per_subspace: int = 16,
        candidate_multiplier: int = 4,
        random_seed: int = 0,
    ) -> IVFProductQuantizedMIPSIndex:
        self.ivfpq_top_neighbor_index = IVFProductQuantizedMIPSIndex.from_store(
            self.store,
            nlist=nlist,
            nprobe=nprobe,
            num_subspaces=num_subspaces,
            codewords_per_subspace=codewords_per_subspace,
            candidate_multiplier=candidate_multiplier,
            random_seed=random_seed,
        )
        return self.ivfpq_top_neighbor_index

    def build_external_ann_top_neighbor_index(
        self,
        *,
        backend: str = "auto",
        candidate_multiplier: int = 4,
        **index_params: object,
    ) -> ExternalANNMIPSIndex:
        self.external_ann_top_neighbor_index = ExternalANNMIPSIndex.from_store(
            self.store,
            backend=backend,
            candidate_multiplier=candidate_multiplier,
            **index_params,
        )
        return self.external_ann_top_neighbor_index

    def build_materialized_top_neighbor_index(
        self,
        *,
        top_l: int,
        exclude_self: bool = True,
    ) -> MaterializedTopKIndex:
        self.materialized_top_neighbor_index = MaterializedTopKIndex.from_store(
            self.store,
            top_l=top_l,
            exclude_self=exclude_self,
        )
        return self.materialized_top_neighbor_index

    def build_community_inverted_index(
        self,
        labels_by_time: np.ndarray | list[list[int]],
    ) -> CommunityInvertedIndex:
        self.community_index = CommunityInvertedIndex.from_labels(np.asarray(labels_by_time))
        return self.community_index

    def build_temporal_trend_index(self) -> TemporalTrendIndex:
        self.temporal_trend_index = TemporalTrendIndex.from_store(self.store)
        return self.temporal_trend_index

    def attach_exact_top_neighbor_index(self, index: ExactMIPSIndex) -> None:
        self.top_neighbor_index = index

    def attach_ann_top_neighbor_index(self, index: RandomProjectionANNMIPSIndex) -> None:
        self.ann_top_neighbor_index = index

    def attach_pq_top_neighbor_index(self, index: ProductQuantizedMIPSIndex) -> None:
        self.pq_top_neighbor_index = index

    def attach_ivfpq_top_neighbor_index(self, index: IVFProductQuantizedMIPSIndex) -> None:
        self.ivfpq_top_neighbor_index = index

    def attach_external_ann_top_neighbor_index(self, index: ExternalANNMIPSIndex) -> None:
        self.external_ann_top_neighbor_index = index

    def attach_materialized_top_neighbor_index(self, index: MaterializedTopKIndex) -> None:
        self.materialized_top_neighbor_index = index

    def attach_community_index(self, index: CommunityInvertedIndex) -> None:
        self.community_index = index

    def attach_temporal_trend_index(self, index: TemporalTrendIndex) -> None:
        self.temporal_trend_index = index

    def resolve_top_neighbor_index(self, index_mode: str):
        if index_mode == "exact":
            return self.top_neighbor_index or self.build_exact_top_neighbor_index()
        if index_mode == "ann":
            return self.ann_top_neighbor_index or self.build_ann_top_neighbor_index()
        if index_mode == "pq":
            return self.pq_top_neighbor_index or self.build_pq_top_neighbor_index()
        if index_mode == "ivfpq":
            return self.ivfpq_top_neighbor_index or self.build_ivfpq_top_neighbor_index()
        if index_mode == "external_ann":
            return (
                self.external_ann_top_neighbor_index
                or self.build_external_ann_top_neighbor_index()
            )
        raise ValueError(f"unsupported index_mode: {index_mode}")

    def save_top_neighbor_indexes(self, directory: str | PathLike[str]) -> dict[str, object]:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, object] = {
            "schema_version": Q2_INDEX_MANIFEST_SCHEMA_VERSION,
            "indexes": {},
        }
        indexes: dict[str, dict[str, object]] = {}

        if self.top_neighbor_index is not None:
            filename = "exact_mips.npz"
            self.top_neighbor_index.save_npz(target / filename)
            indexes["exact_mips"] = {
                "file": filename,
                "nbytes": self.top_neighbor_index.nbytes,
            }
        if self.materialized_top_neighbor_index is not None:
            filename = "materialized_topk.npz"
            self.materialized_top_neighbor_index.save_npz(target / filename)
            indexes["materialized_topk"] = {
                "file": filename,
                "nbytes": self.materialized_top_neighbor_index.nbytes,
                "top_l": self.materialized_top_neighbor_index.top_l,
            }
        if self.ann_top_neighbor_index is not None:
            filename = "ann_mips.npz"
            self.ann_top_neighbor_index.save_npz(target / filename)
            indexes["ann_mips"] = {
                "file": filename,
                "nbytes": self.ann_top_neighbor_index.nbytes,
                "candidate_multiplier": self.ann_top_neighbor_index.candidate_multiplier,
            }
        if self.pq_top_neighbor_index is not None:
            filename = "pq_mips.npz"
            self.pq_top_neighbor_index.save_npz(target / filename)
            indexes["pq_mips"] = {
                "file": filename,
                "nbytes": self.pq_top_neighbor_index.nbytes,
                "num_subspaces": self.pq_top_neighbor_index.num_subspaces,
                "candidate_multiplier": self.pq_top_neighbor_index.candidate_multiplier,
            }
        if self.ivfpq_top_neighbor_index is not None:
            filename = "ivfpq_mips.npz"
            self.ivfpq_top_neighbor_index.save_npz(target / filename)
            indexes["ivfpq_mips"] = {
                "file": filename,
                "nbytes": self.ivfpq_top_neighbor_index.nbytes,
                "nlist": self.ivfpq_top_neighbor_index.nlist,
                "nprobe": self.ivfpq_top_neighbor_index.nprobe,
                "num_subspaces": self.ivfpq_top_neighbor_index.num_subspaces,
                "candidate_multiplier": self.ivfpq_top_neighbor_index.candidate_multiplier,
            }
        if self.external_ann_top_neighbor_index is not None:
            filename = "external_ann_mips.npz"
            self.external_ann_top_neighbor_index.save_npz(target / filename)
            indexes["external_ann_mips"] = {
                "file": filename,
                "nbytes": self.external_ann_top_neighbor_index.nbytes,
                "backend": self.external_ann_top_neighbor_index.backend,
                "candidate_multiplier": (
                    self.external_ann_top_neighbor_index.candidate_multiplier
                ),
            }

        manifest["indexes"] = indexes
        _write_manifest(target, manifest)
        return manifest

    def load_top_neighbor_indexes(self, directory: str | PathLike[str]) -> dict[str, object]:
        source = Path(directory)
        manifest = _read_manifest(source)
        indexes = manifest.get("indexes", {})
        if not isinstance(indexes, dict):
            raise ValueError("Q2 index manifest indexes field must be an object")

        exact = indexes.get("exact_mips")
        if isinstance(exact, dict):
            self.attach_exact_top_neighbor_index(
                ExactMIPSIndex.load_npz(source / str(exact["file"]))
            )
        materialized = indexes.get("materialized_topk")
        if isinstance(materialized, dict):
            self.attach_materialized_top_neighbor_index(
                MaterializedTopKIndex.load_npz(source / str(materialized["file"]))
            )
        ann = indexes.get("ann_mips")
        if isinstance(ann, dict):
            self.attach_ann_top_neighbor_index(
                RandomProjectionANNMIPSIndex.load_npz(source / str(ann["file"]))
            )
        pq = indexes.get("pq_mips")
        if isinstance(pq, dict):
            self.attach_pq_top_neighbor_index(
                ProductQuantizedMIPSIndex.load_npz(source / str(pq["file"]))
            )
        ivfpq = indexes.get("ivfpq_mips")
        if isinstance(ivfpq, dict):
            self.attach_ivfpq_top_neighbor_index(
                IVFProductQuantizedMIPSIndex.load_npz(source / str(ivfpq["file"]))
            )
        external_ann = indexes.get("external_ann_mips")
        if isinstance(external_ann, dict):
            self.attach_external_ann_top_neighbor_index(
                ExternalANNMIPSIndex.load_npz(source / str(external_ann["file"]))
            )
        return manifest

    def save_query_indexes(self, directory: str | PathLike[str]) -> dict[str, object]:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        manifest = self.save_top_neighbor_indexes(target)
        indexes = manifest["indexes"]
        if not isinstance(indexes, dict):
            raise ValueError("query index manifest indexes field must be an object")

        if self.community_index is not None:
            filename = "community_inverted.npz"
            self.community_index.save_npz(target / filename)
            indexes["community_inverted"] = {
                "file": filename,
                "nbytes": self.community_index.nbytes,
                "num_steps": self.community_index.num_steps,
                "num_nodes": self.community_index.num_nodes,
            }
        if self.temporal_trend_index is not None:
            filename = "temporal_trend.npz"
            self.temporal_trend_index.save_npz(target / filename)
            indexes["temporal_trend"] = {
                "file": filename,
                "nbytes": self.temporal_trend_index.nbytes,
                "num_steps": self.temporal_trend_index.num_steps,
                "rank": self.temporal_trend_index.rank,
            }

        _write_manifest(target, manifest)
        return manifest

    def load_query_indexes(self, directory: str | PathLike[str]) -> dict[str, object]:
        manifest = self.load_top_neighbor_indexes(directory)
        source = Path(directory)
        indexes = manifest.get("indexes", {})
        if not isinstance(indexes, dict):
            raise ValueError("query index manifest indexes field must be an object")

        community = indexes.get("community_inverted")
        if isinstance(community, dict):
            self.attach_community_index(
                CommunityInvertedIndex.load_npz(source / str(community["file"]))
            )
        temporal = indexes.get("temporal_trend")
        if isinstance(temporal, dict):
            self.attach_temporal_trend_index(
                TemporalTrendIndex.load_npz(source / str(temporal["file"]))
            )
        return manifest


def _read_manifest(source: Path) -> dict[str, object]:
    with (source / "manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if int(manifest.get("schema_version", -1)) != Q2_INDEX_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            "unsupported Q2 index manifest schema version: "
            f"{manifest.get('schema_version')}"
        )
    return manifest


def _write_manifest(target: Path, manifest: dict[str, object]) -> None:
    with (target / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
