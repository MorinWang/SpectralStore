"""Small helpers for versioned NPZ index artifacts."""

from __future__ import annotations

from typing import Any

import numpy as np


def read_npz_scalar(payload: Any, key: str, *, artifact: str) -> int:
    """Read a required scalar field from an NPZ payload."""
    if key not in payload:
        raise ValueError(f"missing {artifact} field: {key}")
    value = np.asarray(payload[key])
    if value.size != 1:
        raise ValueError(f"{artifact} field must be scalar: {key}")
    return int(value.reshape(-1)[0])
