"""Small, self-contained assembly API example; defaults to CPU and 100 ps.

The point-like bodies and smooth attraction illustrate the API, not a calibrated
molecular model. Replace make_model() with BodyModel.from_fmbd_data(...) and
supply measured/calibrated binding sites and potentials for a real experiment.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from FMBD import Body, BodyModel, BodyState, FMBDSystem
from FMBD.assembly import (
    AssemblyOptions, AssemblySimulation, BindingSite, DockingRule,
    PotentialInteraction,
)


def make_model(device: str = "cpu") -> BodyModel:
    dtype = torch.float64
    z = torch.eye(6, dtype=dtype, device=device) * 1.e6
    kbt = 0.013806504 * 300.0
    return BodyModel(
        name="assembly-example-point",
        X=torch.zeros((1, 3), dtype=dtype, device=device),
        Q0=torch.eye(3, dtype=dtype, device=device)[None],
        phi=torch.zeros((6, 0), dtype=dtype, device=device),
        phi_pos=torch.zeros((1, 3, 0), dtype=dtype, device=device),
        phi_rot=torch.zeros((1, 3, 0), dtype=dtype, device=device),
        K=torch.zeros((0, 0), dtype=dtype, device=device),
        Gamma=torch.zeros((0, 0), dtype=dtype, device=device),
        mu=torch.zeros((0, 0), dtype=dtype, device=device),
        S=torch.zeros((0, 0), dtype=dtype, device=device),
        Bq=torch.zeros((0, 0), dtype=dtype, device=device),
        Z_rigid=z,
        mu_rigid=torch.linalg.inv(z),
        S_rigid=torch.linalg.cholesky(2.0 * kbt * z),
        rigid_reference_center=torch.zeros(3, dtype=dtype, device=device),
        connectivity=np.empty((0, 2), dtype=np.int64),
    )


def build_simulation(output_dir: str | Path, *, device: str = "cpu") -> AssemblySimulation:
    model = make_model(device)
    system = FMBDSystem()
    for name, x in (("a", 0.0), ("b", 2.0)):
        center = model.X.new_tensor([x, 0.0, 0.0])
        system.add_body(name, Body(model, BodyState.at_reference(model, c=center)))

    cutoff_nm, depth_pn_nm = 4.0, 6.0

    def attractive_energy(geometry, context):
        delta = geometry.displacement("a", 0, "b", 0)
        r2 = (delta * delta).sum()
        shape = torch.clamp(1.0 - r2 / cutoff_nm**2, min=0.0)
        # U and its first derivative vanish at the declared cutoff.
        return -depth_pn_nm * shape**2

    system.add_interaction(PotentialInteraction(
        attractive_energy,
        name="compact-attraction",
        config_key="example.compact-attraction.v1:cutoff_nm=4:depth_pn_nm=6",
        affected_body_ids=("a", "b"),
        interaction_range_nm=cutoff_nm,
    ))

    return AssemblySimulation(
        system,
        options=AssemblyOptions(
            box_nm=100.0, dt_mc_ps=10.0, dt_fmbd_ps=5.0,
            seed=7, post_dock_relaxation_ns=200.0,
            snapshot_interval_us=0.00005,
        ),
        binding_sites=(
            BindingSite("a-right", "a", (0,), "R"),
            BindingSite("b-left", "b", (0,), "L"),
        ),
        docking_rules=(DockingRule("R", "L", docked_nm=1.5),),
        output_dir=output_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="assembly_example_output")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--end-us", type=float, default=0.0001,
                        help="absolute physical endpoint in us; default is 100 ps")
    args = parser.parse_args()
    simulation = build_simulation(args.output, device=args.device)
    result = simulation.run(end_us=args.end_us, wall_limit_s=None)
    print(result)


if __name__ == "__main__":
    main()
