"""Torch-facing contract for optional intrabody constitutive force models.

These models replace the modal restoring force of explicitly registered bodies.
They do not replace interbody interactions, mobility, or the time integrator.
"""

from __future__ import annotations

import json
from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class InternalForceModel(Protocol):
    """A body-local, batched replacement for the default ``-K @ q`` law.

    ``force_batch`` returns **negative restoring forces**, with shape ``(B,m)``
    and the same device/dtype as ``q``. Optional reconstructed ``displacement``
    and ``positions`` are body-local ``U`` and ``X + U[..., :3]``; global pose
    must not enter an intrabody law. A provider must not mutate these inputs.
    Evaluations must not advance material history or consume random numbers:
    midpoint integrators may evaluate trial states and retry failed steps.

    Implementations validate the exported basis and their constitutive source
    in ``validate_model``. Optional ``energy_batch`` uses the same arguments and
    returns ``(B,)`` energies in pN nm. Without it, no strain energy is reported
    for an overridden body. Missing energy never changes the restoring force.

    Checkpoint support additionally requires ``restart_signature()`` returning
    a JSON-compatible dictionary identifying all sources and physical options.
    Persistent references/configuration may supply paired
    ``state_dict()/load_state_dict()`` hooks. GPU workspaces and scratch caches
    need not be checkpointed. Evolving history-dependent material laws require
    a separate accepted-step lifecycle and are outside this contract.
    """

    def validate_model(self, body_model: Any) -> None: ...

    def force_batch(
        self, q: torch.Tensor, *, displacement: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


def validate_batch_result(value: Any, q: torch.Tensor, *, energy: bool = False) -> torch.Tensor:
    """Check structure without introducing a device-to-host synchronization."""
    shape = (q.shape[0],) if energy else tuple(q.shape)
    label = "energy_batch" if energy else "force_batch"
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Internal force {label} must return a Torch tensor")
    if tuple(value.shape) != shape:
        raise ValueError(f"Internal force {label} returned shape {tuple(value.shape)}, expected {shape}")
    if value.device != q.device or value.dtype != q.dtype:
        raise ValueError(f"Internal force {label} must preserve q device and dtype")
    return value


def restart_signature(provider: InternalForceModel) -> dict[str, Any]:
    """Require an explicit, portable identity instead of guessing from a class."""
    method = getattr(provider, "restart_signature", None)
    if not callable(method):
        raise ValueError("Internal force checkpoint requires restart_signature()")
    value = method()
    if not isinstance(value, dict):
        raise ValueError("Internal force restart_signature() must return a JSON-compatible dictionary")
    try:
        # Round-trip normalizes tuples and avoids tensor/array equality ambiguity.
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("Internal force restart_signature() must be JSON-compatible") from exc
