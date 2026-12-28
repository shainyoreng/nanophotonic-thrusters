"""Quaternion helpers, scalar-LAST [qx, qy, qz, qw] convention throughout (MODEL.md Section 0
Rule 6). Split out from integrator.py so cda_solver.py can reuse the same rotation logic for the
CDA matrix-precomputation cache (Section 6.5) without a circular import (integrator.py imports
solve_cda/total_fields from cda_solver.py).
"""
from __future__ import annotations

import numpy as np


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate v (shape (3,) or (N,3)) by q."""
    R = quat_to_rotmat(q)
    return v @ R.T


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    R = quat_to_rotmat(q)
    return v @ R


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """q1, q2: shape (4,) (a single quaternion each) or (..., 4) (broadcastable batches, e.g. a
    (T,4) trajectory against a single (4,) reference) -- indexing the last axis with `...`
    rather than unpacking `x,y,z,w = q` is what makes both cases work with the same code."""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], axis=-1)
