"""Optional intrabody force laws; the default runtime remains linear NMA."""

from .base import InternalForceModel

__all__ = ["InternalForceModel", "PySNUPIFixedPairInternalForce"]


def __getattr__(name):
    if name == "PySNUPIFixedPairInternalForce":
        # Keep CPU-only FMBD imports independent of CuPy and PySNUPI.
        from .pysnupi import PySNUPIFixedPairInternalForce
        return PySNUPIFixedPairInternalForce
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
