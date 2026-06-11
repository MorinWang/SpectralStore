"""Community inverted index for Q3 compressed-domain queries."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np

from spectralstore.index._persistence import read_npz_scalar

_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class CommunityInvertedIndex:
    """CSR-like inverted index from `(time, community)` to member nodes."""

    labels_by_time: np.ndarray
    communities_by_time: np.ndarray
    offsets: np.ndarray
    posting_nodes: np.ndarray

    @classmethod
    def from_labels(cls, labels_by_time: np.ndarray) -> "CommunityInvertedIndex":
        labels = np.asarray(labels_by_time, dtype=np.int32)
        if labels.ndim != 2:
            raise ValueError("labels_by_time must be a 2D array")
        if np.any(labels < 0):
            raise ValueError("community labels must be non-negative")

        num_steps = int(labels.shape[0])
        communities = sorted(int(label) for label in np.unique(labels))
        communities_by_time = np.asarray(communities, dtype=np.int32)
        offsets = np.zeros((num_steps, len(communities) + 1), dtype=np.int64)
        posting_lists: list[np.ndarray] = []
        cursor = 0
        for t in range(num_steps):
            offsets[t, 0] = cursor
            for position, community in enumerate(communities):
                members = np.flatnonzero(labels[t] == community).astype(np.int32, copy=False)
                posting_lists.append(members)
                cursor += int(members.size)
                offsets[t, position + 1] = cursor
        posting_nodes = (
            np.concatenate(posting_lists).astype(np.int32, copy=False)
            if posting_lists
            else np.asarray([], dtype=np.int32)
        )
        return cls(
            labels_by_time=labels,
            communities_by_time=communities_by_time,
            offsets=offsets,
            posting_nodes=posting_nodes,
        )

    @property
    def num_steps(self) -> int:
        return int(self.labels_by_time.shape[0])

    @property
    def num_nodes(self) -> int:
        return int(self.labels_by_time.shape[1])

    @property
    def nbytes(self) -> int:
        return int(
            self.labels_by_time.nbytes
            + self.communities_by_time.nbytes
            + self.offsets.nbytes
            + self.posting_nodes.nbytes
        )

    def labels(self, t: int) -> list[int]:
        self._validate_time(t)
        return [int(label) for label in self.labels_by_time[t]]

    def node_community(self, t: int, node: int) -> int:
        self._validate_time(t)
        if node < 0 or node >= self.num_nodes:
            raise IndexError("node index out of range")
        return int(self.labels_by_time[t, node])

    def communities(self, t: int) -> list[int]:
        self._validate_time(t)
        present = [
            int(community)
            for community in self.communities_by_time
            if self._posting_bounds(t, int(community))[0]
            != self._posting_bounds(t, int(community))[1]
        ]
        return present

    def nodes_for(self, t: int, community: int) -> np.ndarray:
        """Return a zero-copy view of member nodes for one posting list."""
        self._validate_time(t)
        start, end = self._posting_bounds(t, community)
        return self.posting_nodes[start:end]

    def nodes(self, t: int, community: int) -> list[int]:
        return [int(node) for node in self.nodes_for(t, community)]

    def save_npz(self, path: str | PathLike[str]) -> None:
        """Persist the inverted index as a versioned NPZ artifact."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            schema_version=np.asarray([_SCHEMA_VERSION], dtype=np.int32),
            labels_by_time=self.labels_by_time,
            communities_by_time=self.communities_by_time,
            offsets=self.offsets,
            posting_nodes=self.posting_nodes,
        )

    @classmethod
    def load_npz(cls, path: str | PathLike[str]) -> "CommunityInvertedIndex":
        """Load a community inverted index saved by :meth:`save_npz`."""
        with np.load(Path(path), allow_pickle=False) as payload:
            version = read_npz_scalar(
                payload,
                "schema_version",
                artifact="community inverted index",
            )
            if int(version) == 1:
                return cls.from_labels(np.asarray(payload["labels_by_time"], dtype=np.int32))
            if int(version) != _SCHEMA_VERSION:
                raise ValueError(
                    "unsupported community inverted index schema version: "
                    f"{int(version)}"
                )
            index = cls(
                labels_by_time=np.asarray(payload["labels_by_time"], dtype=np.int32),
                communities_by_time=np.asarray(
                    payload["communities_by_time"],
                    dtype=np.int32,
                ),
                offsets=np.asarray(payload["offsets"], dtype=np.int64),
                posting_nodes=np.asarray(
                    payload["posting_nodes" if "posting_nodes" in payload else "nodes"],
                    dtype=np.int32,
                ),
            )
        index._validate_shapes()
        return index

    def _posting_bounds(self, t: int, community: int) -> tuple[int, int]:
        if community < 0:
            raise ValueError("community must be non-negative")
        position = np.searchsorted(self.communities_by_time, int(community))
        if (
            position >= self.communities_by_time.size
            or int(self.communities_by_time[position]) != int(community)
        ):
            return 0, 0
        return int(self.offsets[t, position]), int(self.offsets[t, position + 1])

    def _validate_time(self, t: int) -> None:
        if t < 0 or t >= self.num_steps:
            raise IndexError("time index out of range")

    def _validate_shapes(self) -> None:
        if self.labels_by_time.ndim != 2:
            raise ValueError("labels_by_time must be a 2D array")
        if self.communities_by_time.ndim != 1:
            raise ValueError("communities_by_time must be a vector")
        if self.offsets.shape != (
            self.labels_by_time.shape[0],
            self.communities_by_time.size + 1,
        ):
            raise ValueError("community offsets shape does not match labels")
        if self.posting_nodes.ndim != 1:
            raise ValueError("posting_nodes must be a vector")
        if self.offsets.size and int(self.offsets[-1, -1]) != int(self.posting_nodes.size):
            raise ValueError("community postings offsets do not match node array length")
