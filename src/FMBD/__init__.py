"""Torch-based flexible multibody Brownian dynamics runtime.

The primary :mod:`FMBD` API uses Torch tensors on CPU or CUDA. The former
NumPy/CuPy implementation remains available as :mod:`FMBD.legacy_numpy_cupy`
for archived workflows and result reproduction.
"""

from .core import (
    Body, BodyModel, BodyState, DynamicsOptions, FMBDSystem, GeneralizedForce,
    NodalWrench, ReconstructedBody, project_nodal_wrench, reconstruct,
)
from .dynamics import IntegratorOptions, OverdampedFMBDIntegrator
from .interaction import (
    BatchedBindingInteraction,
    DockingMorseParameters,
    DockingCalibration,
    calibrate_docking_morse,
    CollectiveAxialTorsionInteraction,
    DebyeHuckelInteraction,
    EulerBernoulliBeamInteraction,
    FunctionalInteraction,
    Interaction,
    InteractionResult,
    MorsePairInteraction,
    mgcl2_ionic_strength_mM,
)
from .observer import (
    DCDTrajectoryWriter, InterBodyBond, Observer, PDBTopologyWriter,
    SimulationLogWriter,
    MMCIFTopologyWriter, PSFTopologyWriter, write_vmd_loader,
)
from .protocol import PiecewiseProtocol, SimulationContext
from .simulation import Simulation, StepResult
from .cuda_graph import CUDAGraphRunner
from .interaction.gpu_pair import GPUCellPairInteraction
from .constitutive import InternalForceModel

__all__ = [
    "BatchedBindingInteraction",
    "DockingMorseParameters",
    "DockingCalibration",
    "calibrate_docking_morse",
    "Body",
    "BodyModel",
    "BodyState",
    "CUDAGraphRunner",
    "GPUCellPairInteraction",
    "CollectiveAxialTorsionInteraction",
    "DCDTrajectoryWriter",
    "DebyeHuckelInteraction",
    "DynamicsOptions",
    "EulerBernoulliBeamInteraction",
    "FMBDSystem",
    "FunctionalInteraction",
    "GeneralizedForce",
    "IntegratorOptions",
    "InterBodyBond",
    "Interaction",
    "InteractionResult",
    "InternalForceModel",
    "MorsePairInteraction",
    "NodalWrench",
    "Observer",
    "OverdampedFMBDIntegrator",
    "PDBTopologyWriter",
    "MMCIFTopologyWriter",
    "PSFTopologyWriter",
    "write_vmd_loader",
    "PiecewiseProtocol",
    "PySNUPIFixedPairInternalForce",
    "ReconstructedBody",
    "Simulation",
    "SimulationContext",
    "SimulationLogWriter",
    "StepResult",
    "mgcl2_ionic_strength_mM",
    "project_nodal_wrench",
    "reconstruct",
]


def __getattr__(name):
    if name == "PySNUPIFixedPairInternalForce":
        from .constitutive import PySNUPIFixedPairInternalForce
        return PySNUPIFixedPairInternalForce
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
