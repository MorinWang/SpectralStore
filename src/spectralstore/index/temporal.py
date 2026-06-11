"""Temporal B+ tree index for Q4 compressed-domain queries."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np

from spectralstore.compression import FactorizedTemporalStore
from spectralstore.index._persistence import read_npz_scalar

_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class TemporalBPlusTree:
    """Compact B+ tree over integer time keys.

    Leaf nodes store contiguous time-key blocks. Internal levels store separator
    keys for routing. Q4 range scans use the leaf chain, which mirrors the B+
    tree access pattern without storing dense graph snapshots.
    """

    leaf_keys: np.ndarray
    leaf_values: np.ndarray
    leaf_lengths: np.ndarray
    level_separators: tuple[np.ndarray, ...]
    fanout: int

    @classmethod
    def build(
        cls,
        keys: np.ndarray,
        values: np.ndarray,
        *,
        fanout: int = 32,
    ) -> "TemporalBPlusTree":
        ordered_keys = np.asarray(keys, dtype=np.int32)
        ordered_values = np.asarray(values, dtype=float)
        if ordered_keys.ndim != 1:
            raise ValueError("keys must be a vector")
        if ordered_values.ndim != 2:
            raise ValueError("values must be a matrix")
        if ordered_keys.size != ordered_values.shape[0]:
            raise ValueError("keys and values must have matching rows")
        if ordered_keys.size and np.any(np.diff(ordered_keys) <= 0):
            raise ValueError("keys must be strictly increasing")
        branch = max(2, int(fanout))

        num_leaves = max(1, int(np.ceil(max(ordered_keys.size, 1) / branch)))
        rank = int(ordered_values.shape[1])
        leaf_keys = np.full((num_leaves, branch), -1, dtype=np.int32)
        leaf_values = np.zeros((num_leaves, branch, rank), dtype=float)
        leaf_lengths = np.zeros(num_leaves, dtype=np.int32)
        for leaf in range(num_leaves):
            start = leaf * branch
            end = min(start + branch, ordered_keys.size)
            length = end - start
            leaf_lengths[leaf] = length
            if length > 0:
                leaf_keys[leaf, :length] = ordered_keys[start:end]
                leaf_values[leaf, :length] = ordered_values[start:end]

        leaf_first_keys = leaf_keys[:, 0]
        levels = _build_separator_levels(leaf_first_keys, branch)
        return cls(
            leaf_keys=leaf_keys,
            leaf_values=leaf_values,
            leaf_lengths=leaf_lengths,
            level_separators=levels,
            fanout=branch,
        )

    @property
    def nbytes(self) -> int:
        return int(
            self.leaf_keys.nbytes
            + self.leaf_values.nbytes
            + self.leaf_lengths.nbytes
            + sum(level.nbytes for level in self.level_separators)
        )

    def range_values(self, t1: int, t2: int) -> np.ndarray:
        """Return temporal weight rows for `[t1, t2]` via leaf range scan."""
        if t1 > t2:
            raise ValueError("t1 must be less than or equal to t2")
        start_leaf = self._find_leaf(t1)
        rows = []
        for leaf in range(start_leaf, self.leaf_lengths.size):
            length = int(self.leaf_lengths[leaf])
            if length == 0:
                continue
            keys = self.leaf_keys[leaf, :length]
            if int(keys[0]) > t2:
                break
            keep = (keys >= t1) & (keys <= t2)
            if np.any(keep):
                rows.append(self.leaf_values[leaf, :length][keep])
            if int(keys[-1]) >= t2:
                break
        if not rows:
            return np.zeros((0, self.leaf_values.shape[2]), dtype=float)
        return np.vstack(rows)

    def _find_leaf(self, key: int) -> int:
        if self.leaf_lengths.size == 1:
            return 0
        leaf_first_keys = self.level_separators[0]
        position = int(np.searchsorted(leaf_first_keys, int(key), side="right") - 1)
        return min(max(position, 0), self.leaf_lengths.size - 1)


@dataclass(frozen=True)
class TemporalTrendIndex:
    """B+ tree backed temporal trend index for Q4 factor trends."""

    left: np.ndarray
    right: np.ndarray
    temporal_weights: np.ndarray
    bplus_tree: TemporalBPlusTree

    @classmethod
    def from_store(
        cls,
        store: FactorizedTemporalStore,
        *,
        fanout: int = 32,
    ) -> "TemporalTrendIndex":
        temporal_weights = np.asarray(store.temporal * store.lambdas, dtype=float)
        keys = np.arange(store.num_steps, dtype=np.int32)
        return cls(
            left=np.asarray(store.left, dtype=float),
            right=np.asarray(store.right, dtype=float),
            temporal_weights=temporal_weights,
            bplus_tree=TemporalBPlusTree.build(keys, temporal_weights, fanout=fanout),
        )

    @property
    def num_steps(self) -> int:
        return int(self.temporal_weights.shape[0])

    @property
    def num_nodes(self) -> int:
        return int(self.left.shape[0])

    @property
    def rank(self) -> int:
        return int(self.left.shape[1])

    @property
    def nbytes(self) -> int:
        return int(self.left.nbytes + self.right.nbytes + self.bplus_tree.nbytes)

    def trend(self, u: int, v: int, t1: int, t2: int) -> list[float]:
        self._validate_node(u, "source")
        self._validate_node(v, "target")
        self._validate_range(t1, t2)
        pair_weights = self.left[u] * self.right[v]
        values = self.bplus_tree.range_values(t1, t2) @ pair_weights
        return [float(value) for value in values]

    def save_npz(self, path: str | PathLike[str]) -> None:
        """Persist the temporal B+ tree trend index as a versioned NPZ artifact."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        level_count = len(self.bplus_tree.level_separators)
        payload = {
            "schema_version": np.asarray([_SCHEMA_VERSION], dtype=np.int32),
            "left": self.left,
            "right": self.right,
            "temporal_weights": self.temporal_weights,
            "fanout": np.asarray([self.bplus_tree.fanout], dtype=np.int32),
            "leaf_keys": self.bplus_tree.leaf_keys,
            "leaf_values": self.bplus_tree.leaf_values,
            "leaf_lengths": self.bplus_tree.leaf_lengths,
            "level_count": np.asarray([level_count], dtype=np.int32),
        }
        for index, level in enumerate(self.bplus_tree.level_separators):
            payload[f"level_{index}"] = level
        np.savez_compressed(target, **payload)

    @classmethod
    def load_npz(cls, path: str | PathLike[str]) -> "TemporalTrendIndex":
        """Load a temporal trend index saved by :meth:`save_npz`."""
        with np.load(Path(path), allow_pickle=False) as payload:
            version = read_npz_scalar(
                payload,
                "schema_version",
                artifact="temporal trend index",
            )
            if int(version) == 1:
                left = np.asarray(payload["left"], dtype=float)
                right = np.asarray(payload["right"], dtype=float)
                temporal_weights = np.asarray(payload["temporal_weights"], dtype=float)
                index = cls(
                    left=left,
                    right=right,
                    temporal_weights=temporal_weights,
                    bplus_tree=TemporalBPlusTree.build(
                        np.arange(temporal_weights.shape[0], dtype=np.int32),
                        temporal_weights,
                    ),
                )
            elif int(version) == _SCHEMA_VERSION:
                level_count = read_npz_scalar(
                    payload,
                    "level_count",
                    artifact="temporal trend index",
                )
                levels = tuple(
                    np.asarray(payload[f"level_{index}"], dtype=np.int32)
                    for index in range(level_count)
                )
                index = cls(
                    left=np.asarray(payload["left"], dtype=float),
                    right=np.asarray(payload["right"], dtype=float),
                    temporal_weights=np.asarray(payload["temporal_weights"], dtype=float),
                    bplus_tree=TemporalBPlusTree(
                        leaf_keys=np.asarray(payload["leaf_keys"], dtype=np.int32),
                        leaf_values=np.asarray(payload["leaf_values"], dtype=float),
                        leaf_lengths=np.asarray(payload["leaf_lengths"], dtype=np.int32),
                        level_separators=levels,
                        fanout=read_npz_scalar(
                            payload,
                            "fanout",
                            artifact="temporal trend index",
                        ),
                    ),
                )
            else:
                raise ValueError(
                    f"unsupported temporal trend index schema version: {int(version)}"
                )
        index._validate_shapes()
        return index

    def _validate_shapes(self) -> None:
        if self.left.ndim != 2:
            raise ValueError("left must be a matrix")
        if self.right.ndim != 2:
            raise ValueError("right must be a matrix")
        if self.temporal_weights.ndim != 2:
            raise ValueError("temporal_weights must be a matrix")
        if self.left.shape != self.right.shape:
            raise ValueError("left and right factor shapes must match")
        if self.temporal_weights.shape[1] != self.rank:
            raise ValueError("temporal weight dimension must match factor rank")
        if self.bplus_tree.leaf_values.shape[2] != self.rank:
            raise ValueError("B+ tree leaf value rank must match factor rank")

    def _validate_node(self, node: int, label: str) -> None:
        if node < 0 or node >= self.num_nodes:
            raise IndexError(f"{label} node index out of range")

    def _validate_range(self, t1: int, t2: int) -> None:
        if t1 > t2:
            raise ValueError("t1 must be less than or equal to t2")
        if t1 < 0 or t2 >= self.num_steps:
            raise IndexError("time index out of range")


def _build_separator_levels(leaf_first_keys: np.ndarray, fanout: int) -> tuple[np.ndarray, ...]:
    levels = [np.asarray(leaf_first_keys, dtype=np.int32)]
    current = levels[0]
    while current.size > fanout:
        current = current[::fanout]
        levels.append(np.asarray(current, dtype=np.int32))
    return tuple(levels)
