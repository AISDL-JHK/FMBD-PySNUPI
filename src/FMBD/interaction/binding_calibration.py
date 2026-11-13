"""Offline calibration of short-range binding against a target external wrench."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .binding import DockingMorseParameters


@dataclass(frozen=True)
class DockingCalibration:
    """Parameters and residual wrench of a reference-pose calibration."""

    parameters: DockingMorseParameters
    target_distances_nm: np.ndarray
    radial_preloads_pN: np.ndarray
    reference_origin_b_nm: np.ndarray
    residual_force_on_b_pN: np.ndarray
    residual_torque_on_b_pN_nm: np.ndarray
    rotation_length_nm: float
    wrench_matrix_condition: float


def calibrate_docking_morse(
    reference_a: Any,
    reference_b: Any,
    attachment_pairs: Any,
    *,
    force_on_b_pN: Any,
    torque_on_b_pN_nm: Any,
    torque_origin_b_nm: Any,
    depth_kbt: Any = 8.0,
    inverse_range_nm: Any = 3.0,
    temperature: float = 300.0,
    switch_on_nm: float = 1.0,
    cutoff_nm: float = 2.0,
    relative_wrench_tolerance: float = 1.e-7,
) -> DockingCalibration:
    """Balance a nonbinding wrench at a prescribed docked geometry.

    Supply global reference coordinates and force/torque ON BODY B from DH and
    any other interactions except the new Morse docking term. Torque must be
    expressed about ``torque_origin_b_nm``. The broad capture term must either
    have zero derivative at this pose or be included in the supplied wrench.

    First solve nonnegative radial preloads for all six wrench components.
    Then invert the Morse derivative on its positive-stiffness attractive
    branch to obtain bare Morse minima below the intended distances. This
    guarantees reference wrench cancellation within tolerance, not stability;
    inspect the combined curvature and the integrator's relaxation rates.

    This CPU/SciPy preparation runs once. Runtime uses only the resulting
    parameter arrays in BatchedBindingInteraction's tensor batch. Recalibrate
    after changing reference geometry, DH parameters, or the exclusion list.
    """
    def array(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=np.float64)

    xa, xb = array(reference_a), array(reference_b)
    if any(x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all() for x in (xa, xb)):
        raise ValueError("reference coordinates must be finite (N, 3) arrays")
    if isinstance(attachment_pairs, torch.Tensor):
        attachment_pairs = attachment_pairs.detach().cpu().numpy()
    pairs = np.asarray(attachment_pairs)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs) or not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError("attachment_pairs must contain integer node pairs")
    if np.any(pairs < 0) or np.any(pairs[:, 0] >= len(xa)) or np.any(pairs[:, 1] >= len(xb)):
        raise IndexError("attachment node index out of range")
    if len(np.unique(pairs, axis=0)) != len(pairs):
        raise ValueError("duplicate attachment pairs would double-count binding")
    force, torque, origin = array(force_on_b_pN), array(torque_on_b_pN_nm), array(torque_origin_b_nm)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (force, torque, origin)):
        raise ValueError("force, torque and torque origin must be finite three-vectors")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not (np.isfinite(switch_on_nm) and np.isfinite(cutoff_nm) and 0 < switch_on_nm < cutoff_nm):
        raise ValueError("require 0 < switch_on_nm < cutoff_nm")
    if not np.isfinite(relative_wrench_tolerance) or relative_wrench_tolerance <= 0:
        raise ValueError("relative_wrench_tolerance must be finite and positive")
    pa, pb = xa[pairs[:, 0]], xb[pairs[:, 1]]
    target = np.linalg.norm(pb-pa, axis=1)
    if np.any(target <= 0) or np.any(target >= switch_on_nm):
        raise ValueError("target distances must be positive and below docking switch-on")
    normal = (pb-pa)/target[:, None]
    center = pb.mean(axis=0)
    lever = pb-center
    rotation_length = float(np.sqrt(np.mean(np.sum(lever**2, axis=1))))
    if rotation_length <= 1.e-12:
        raise ValueError("attachment geometry cannot define a rotational length scale")
    centered_torque = torque + np.cross(origin-center, force)
    matrix = np.column_stack((normal, np.cross(lever, normal)/rotation_length)).T
    rank = np.linalg.matrix_rank(matrix)
    desired = np.r_[force, centered_torque/rotation_length]
    # Calibration is optional: importing the Torch runtime must not require
    # SciPy on servers that only consume already prepared parameter arrays.
    try:
        from scipy.optimize import nnls
    except ImportError as error:
        raise ImportError("Docking calibration requires scipy; install the calibration extra") from error
    preload, _ = nnls(matrix, desired)
    residual = desired-matrix@preload
    if np.linalg.norm(residual) > relative_wrench_tolerance*max(1., np.linalg.norm(desired)):
        raise ValueError("nonnegative radial preloads cannot balance the supplied reference wrench")

    def per_pair(value, name):
        try:
            result = np.broadcast_to(array(value), (len(pairs),)).copy()
        except ValueError as error:
            raise ValueError(f"{name} must be scalar or one value per attachment pair") from error
        if not np.isfinite(result).all() or np.any(result <= 0):
            raise ValueError(f"{name} must be finite and positive")
        return result

    depth = per_pair(depth_kbt, "depth_kbt")
    alpha = per_pair(inverse_range_nm, "inverse_range_nm")
    energy = depth*(.013806504*temperature)
    discriminant = 1.-2.*preload/(energy*alpha)
    if np.any(discriminant <= 0):
        raise ValueError("Morse peak attraction is too small for the required preload; increase depth or inverse range")
    exponential = .5*(1.+np.sqrt(discriminant))
    rest = target+np.log(exponential)/alpha
    if np.any(rest < 0):
        raise ValueError("calibrated bare Morse minimum would have a negative distance")
    residual_torque_center = residual[3:]*rotation_length
    residual_torque_origin = residual_torque_center+np.cross(center-origin, residual[:3])
    return DockingCalibration(
        parameters=DockingMorseParameters(rest, depth, alpha, switch_on_nm, cutoff_nm),
        target_distances_nm=target.copy(), radial_preloads_pN=preload,
        reference_origin_b_nm=origin.copy(), residual_force_on_b_pN=residual[:3],
        residual_torque_on_b_pN_nm=residual_torque_origin, rotation_length_nm=rotation_length,
        wrench_matrix_condition=float(np.linalg.cond(matrix)) if rank == 6 else float("inf"),
    )
