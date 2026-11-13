"""Prepare fixed electrostatic exclusions from an intended docked geometry."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch


def docked_interface_exclusions(
    reference_a: np.ndarray | torch.Tensor,
    reference_b: np.ndarray | torch.Tensor,
    attachment_pairs: Sequence[Sequence[int]] | np.ndarray,
    *,
    radius_nm: float,
) -> np.ndarray:
    """Return cross-body pairs between two local interface patches.

    Supply global coordinates of the *intended docked state*, even when the
    actual simulation starts from separated bodies. Each patch is the union
    of radius-``radius_nm`` balls around that body's attachment nodes. All
    pairs between the two patches are excluded; nodes outside either patch
    retain electrostatics. Indices are zero-based and body-local.

    This is an offline, CPU preparation step. Save its result and pass it to
    ``DebyeHuckelInteraction(excluded_pairs=...)``. Do not recompute patches
    from moving coordinates during integration. The radius is a modelling
    choice, not an automatically inferred electrostatic screening length.
    """
    if not math.isfinite(radius_nm) or radius_nm <= 0:
        raise ValueError("radius_nm must be finite and positive")

    def coordinates(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        result = np.asarray(value, dtype=np.float64)
        if result.ndim != 2 or result.shape[1] != 3 or not np.isfinite(result).all():
            raise ValueError("reference coordinates must be finite arrays of shape (N, 3)")
        return result

    xa, xb = coordinates(reference_a), coordinates(reference_b)
    if isinstance(attachment_pairs, torch.Tensor):
        attachment_pairs = attachment_pairs.detach().cpu().numpy()
    pairs = np.asarray(attachment_pairs)
    if pairs.shape == (0,):
        pairs = np.empty((0, 2), dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("attachment_pairs must have shape (N, 2)")
    if not np.issubdtype(pairs.dtype, np.integer):
        raise TypeError("attachment_pairs must contain integer node indices")
    if np.any(pairs < 0) or np.any(pairs[:, 0] >= len(xa)) or np.any(pairs[:, 1] >= len(xb)):
        raise IndexError("attachment node index out of range")
    if len(pairs) == 0:
        return np.empty((0, 2), dtype=np.int64)

    # Select patches independently: the result removes only patch A--patch B
    # interactions, not every interaction involving a node in either patch.
    def patch(x, anchors):
        near = np.zeros(len(x), dtype=bool)
        for anchor in np.unique(anchors):
            near |= np.sum((x - x[anchor]) ** 2, axis=1) <= radius_nm**2
        return np.flatnonzero(near)

    ia, ib = patch(xa, pairs[:, 0]), patch(xb, pairs[:, 1])
    return np.column_stack((np.repeat(ia, len(ib)), np.tile(ib, len(ia))))
