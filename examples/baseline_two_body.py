"""Minimal reusable FMBD-SNUPI application template.

Before running, replace the two ``FMBD_data.pkl`` paths and selected node pairs
with data for your experiment. PySNUPI creates each input offline; the FMBD
runtime loads the artifact without importing PySNUPI.
"""

from __future__ import annotations

import torch

from FMBD import (
    Body,
    BodyModel,
    BodyState,
    DCDTrajectoryWriter,
    DynamicsOptions,
    FMBDSystem,
    IntegratorOptions,
    InterBodyBond,
    OverdampedFMBDIntegrator,
    MMCIFTopologyWriter,
    PiecewiseProtocol,
    Simulation,
)
from FMBD.interaction import DebyeHuckelInteraction, MorsePairInteraction


def main() -> None:
    # Torch runs the same model on CPU or CUDA. Select a CUDA device explicitly
    # for production runs when more than one GPU is present.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64

    # Offline artifacts exported by PySNUPI's ROM/FMDB input workflow.
    model_a = BodyModel.from_fmbd_data(
        "body_a/FMBD_data.pkl", device=device, dtype=dtype,
    )
    model_b = BodyModel.from_fmbd_data(
        "body_b/FMBD_data.pkl", device=device, dtype=dtype,
    )

    # Runtime state: q is flexible deformation; R/c are rigid pose.
    state_a = BodyState.at_reference(model_a)
    state_b = BodyState.at_reference(
        model_b,
        c=torch.tensor([10.0, 0.0, 0.0], device=device, dtype=dtype),
    )

    system = FMBDSystem()
    system.add_body("a", Body(model_a, state_a, dynamics=DynamicsOptions(pose_brownian=False, modal_brownian=True)))
    system.add_body("b", Body(model_b, state_b, dynamics=DynamicsOptions(pose_brownian=False, modal_brownian=True)))

    # Optional selected-pair attraction.  Replace with your own node pairs.
    stacking_pairs = [[0, 0]]
    system.add_interaction(MorsePairInteraction("a", "b", stacking_pairs, epsilon=42.2, a=2.475, r0=0.3831))

    # Optional generic screened electrostatic repulsion.  Supply exclusions
    # when selected nodes should not also participate in electrostatics.
    system.add_interaction(DebyeHuckelInteraction(
        "a", "b", charge=0.7,
        excluded_nodes_a=[pair[0] for pair in stacking_pairs],
        excluded_nodes_b=[pair[1] for pair in stacking_pairs],
    ))

    protocol = PiecewiseProtocol(
        key="Mg_mM",
        schedule=[(25.0, 10_000), (5.0, 10_000), (25.0, 10_000)],
        dt=5.0,
    )
    integrator = OverdampedFMBDIntegrator(
        dt=5.0,
        options=IntegratorOptions(max_translation_step=0.25, max_rotation_step=0.02, max_modal_step=0.50),
        generator=torch.Generator(device=device).manual_seed(0),
    )

    observers = [
        MMCIFTopologyWriter("output/system.cif", inter_body_bonds=[InterBodyBond("a", 0, "b", 0)]),
        DCDTrajectoryWriter("output/trajectory.dcd", every=1_000),
    ]
    simulation = Simulation(
        system, protocol, integrator, observers=observers, output_dir="output",
    )

    def report(result) -> None:
        if (result.context.step + 1) % 1_000 == 0:
            total = sum(float(value.detach().cpu()) for value in result.energies.values())
            print(f"step={result.context.step + 1:7d}  Mg={result.context.environment['Mg_mM']:4.1f} mM  E={total:.5e}")

    simulation.run(diagnostics_every=1_000, callback=report)


if __name__ == "__main__":
    main()
