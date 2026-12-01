"""Behavioral checks for hybrid clocks, topology, relaxation and restart."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from FMBD import (
    Body, BodyModel, BodyState, DynamicsOptions, FMBDSystem,
    FunctionalInteraction, InteractionResult,
)
from FMBD.assembly import (
    AssemblyOptions, AssemblySimulation, BindingSite, DockingRule,
    PotentialInteraction,
)
from FMBD.assembly.state import make_cluster


def _model():
    dtype = torch.float64
    z = torch.eye(6, dtype=dtype) * 1.e6
    kbt = 0.013806504 * 300.0
    return BodyModel(
        name="assembly-test-point", X=torch.zeros((1, 3), dtype=dtype),
        Q0=torch.eye(3, dtype=dtype)[None],
        phi=torch.zeros((6, 0), dtype=dtype),
        phi_pos=torch.zeros((1, 3, 0), dtype=dtype),
        phi_rot=torch.zeros((1, 3, 0), dtype=dtype),
        K=torch.zeros((0, 0), dtype=dtype), Gamma=torch.zeros((0, 0), dtype=dtype),
        mu=torch.zeros((0, 0), dtype=dtype), S=torch.zeros((0, 0), dtype=dtype),
        Bq=torch.zeros((0, 0), dtype=dtype), Z_rigid=z,
        mu_rigid=torch.linalg.inv(z), S_rigid=torch.linalg.cholesky(2*kbt*z),
        rigid_reference_center=torch.zeros(3, dtype=dtype),
        connectivity=np.empty((0, 2), dtype=np.int64),
    )


def _system(positions, *, brownian=False):
    model = _model()
    system = FMBDSystem()
    for name, x in positions.items():
        state = BodyState.at_reference(model, c=model.X.new_tensor([x, 0.0, 0.0]))
        system.add_body(name, Body(model, state,
            dynamics=DynamicsOptions(pose_brownian=brownian, modal_brownian=False)))
    return system


def _options(**kwargs):
    return AssemblyOptions(box_nm=100.0, seed=42, **kwargs)


def test_force_only_interaction_retains_full_fmbd_and_shared_clock():
    system = _system({"a": 0.0, "b": 20.0, "c": 40.0})
    system.add_interaction(FunctionalInteraction(
        lambda system, context, diagnostics: InteractionResult(), name="force-only"))
    simulation = AssemblySimulation(system, options=_options())
    result = simulation.step()
    assert result.phase == "fmbd"
    assert simulation.active == {"a", "b", "c"}
    assert simulation.time_ps == 10.0
    assert simulation.stats["fmbd_steps"] == 2
    assert simulation.stats["fmbd_body_steps"] == 6
    assert simulation.stats["mc_sweeps"] == 0


def test_near_pair_and_remote_mc_advance_one_clock():
    system = _system({"a": 0.0, "b": 1.0, "c": 30.0})
    cutoff = 4.0

    def energy(geometry, context):
        d = geometry.displacement("a", 0, "b", 0)
        return -torch.clamp(1-(d*d).sum()/cutoff**2, min=0.0)**2

    system.add_interaction(PotentialInteraction(energy, config_key="compact-v1",
        affected_body_ids=("a", "b"), interaction_range_nm=cutoff))
    simulation = AssemblySimulation(system, options=_options())
    result = simulation.step()
    assert result.phase == "mixed"
    assert simulation.time_ps == 10.0
    assert simulation.active == {"a", "b"}
    assert simulation.stats["fmbd_steps"] == 2
    assert simulation.stats["fmbd_body_steps"] == 4
    assert simulation.stats["mc_sweeps"] == 1
    assert simulation.stats["mc_attempts"] == 1
    assert set(simulation.clusters) == {("a",), ("b",), ("c",)}


def test_final_physical_endpoint_can_split_a_macro_step():
    simulation = AssemblySimulation(_system({"a": 0.0}), options=_options())
    result = simulation.run(end_us=17.0/1.e6)
    assert result["status"] == "finished"
    assert simulation.time_ps == pytest.approx(17.0)
    assert simulation.stats["mc_sweeps"] == 2
    assert simulation.event_history[-1]["reason"] == "time_reached"


def _bonding_simulation(*, three=False, relaxation_ns=0.02):
    positions = {"a": 0.0, "b": 1.0}
    sites = [BindingSite("aR", "a", (0,), "AB_R"),
             BindingSite("bL", "b", (0,), "AB_L")]
    rules = [DockingRule("AB_R", "AB_L", dwell_ns=0.0, release_dwell_ns=0.0)]
    if three:
        positions["c"] = 30.0
        sites += [BindingSite("bR", "b", (0,), "BC_R"),
                  BindingSite("cL", "c", (0,), "BC_L")]
        rules += [DockingRule("BC_R", "BC_L", dwell_ns=0.0, release_dwell_ns=0.0)]
    return AssemblySimulation(_system(positions),
        options=_options(post_dock_relaxation_ns=relaxation_ns),
        binding_sites=sites, docking_rules=rules)


def test_later_docking_keeps_merged_component_until_latest_relaxation_deadline():
    simulation = _bonding_simulation(three=True)
    simulation.step()  # a-b docks at 10 ps; minimum hold until 30 ps.
    assert simulation.clusters == (("a", "b"), ("c",))
    assert simulation.stats["dockings"] == 1
    simulation.step()
    # Introduce a third body while a-b is still explicitly flexible. This is
    # a controlled geometry perturbation, not a production initial condition.
    simulation.system.bodies["c"].state.c[0] = 2.0
    simulation.system.reconstruct_all()
    simulation.step()  # b-c docks at 30 ps; merged minimum hold until 50 ps.
    assert simulation.clusters == (("a", "b", "c"),)
    assert simulation.stats["dockings"] == 2
    assert simulation.active == {"a", "b", "c"}
    assert max(v["until_ps"] for v in simulation.relaxation.values()) == 50.0
    simulation.step()
    assert simulation.time_ps == 40.0
    assert simulation.active == {"a", "b", "c"}
    simulation.step()
    assert simulation.time_ps == 50.0
    assert not simulation.active
    assert not simulation.relaxation
    completed = [r for r in simulation.event_history
                 if r["event"] == "post_dock_relaxation_completed"]
    assert len(completed) == 2
    assert min(r["elapsed_ns"] for r in completed) >= 0.02


def test_release_cancels_pending_relaxation_and_unlocks_sites():
    simulation = _bonding_simulation(relaxation_ns=0.2)
    simulation.step()
    assert len(simulation.bonds) == 1
    simulation.system.bodies["b"].state.c[0] = 20.0
    simulation.system.reconstruct_all()
    simulation.step()
    assert not simulation.bonds
    assert not simulation.relaxation
    assert simulation.clusters == (("a",), ("b",))
    assert simulation.stats["releases"] == 1
    assert any(r["event"] == "post_dock_relaxation_cancelled"
               for r in simulation.event_history)


def _mc_simulation():
    return AssemblySimulation(_system({"a": 0.0, "b": 20.0}, brownian=True),
                              options=_options())


def test_restart_preserves_mc_noise_frame_and_rng(tmp_path):
    uninterrupted = _mc_simulation()
    for _ in range(3):
        uninterrupted.step()
    checkpoint = tmp_path/"restart.pt"
    uninterrupted.save_restart(checkpoint)
    for _ in range(3):
        uninterrupted.step()

    restored = _mc_simulation()
    restored.load_restart(checkpoint)
    for _ in range(3):
        restored.step()
    assert restored.time_ps == uninterrupted.time_ps
    assert restored.stats == uninterrupted.stats
    for name, body in uninterrupted.system.bodies.items():
        other = restored.system.bodies[name]
        for field in ("q", "R", "c"):
            torch.testing.assert_close(getattr(other.state, field), getattr(body.state, field), rtol=0, atol=0)


def test_restart_rejects_changed_custom_physics_key(tmp_path):
    def build(config_key):
        system = _system({"a": 0.0, "b": 20.0})
        system.add_interaction(PotentialInteraction(
            lambda g, c: (g.displacement("a", 0, "b", 0)**2).sum(),
            config_key=config_key, name="custom-energy"))
        return AssemblySimulation(system, options=_options())

    original = build("spring-v1:k=1")
    path = tmp_path/"restart.pt"
    original.save_restart(path)
    changed = build("spring-v1:k=2")
    with pytest.raises(ValueError):
        changed.load_restart(path)


def test_cluster_mobility_changes_when_two_bodies_are_combined():
    system = _system({"a": -1.0, "b": 1.0})
    single = make_cluster(system, ("a",), _options().kBT)
    dimer = make_cluster(system, ("a", "b"), _options().kBT)
    # Equal independent isotropic drag gives exactly half the translational
    # diffusion at the symmetric cluster mobility center, and slower rotation.
    torch.testing.assert_close(dimer.diffusion[:3, :3], single.diffusion[:3, :3]*0.5)
    assert bool(torch.all(torch.diag(dimer.diffusion[3:, 3:])
                          <= torch.diag(single.diffusion[3:, 3:])*0.5))


def test_pending_relaxation_survives_checkpoint(tmp_path):
    original = _bonding_simulation()
    original.step()
    path = tmp_path/"restart.pt"
    original.save_restart(path)
    restored = _bonding_simulation()
    restored.load_restart(path)
    restored.step()
    assert restored.time_ps == 20.0
    assert restored.active == {"a", "b"}
    assert len(restored.relaxation) == 1
    restored.step()
    assert restored.time_ps == 30.0
    assert not restored.active
    assert not restored.relaxation


def test_restart_does_not_reinitialize_restored_interaction_state(tmp_path):
    class StatefulForce:
        name = "stateful-force"
        config_key = "stateful-force-v1"

        def __init__(self):
            self.initializations = 0
            self.calls = 0

        def initialize(self, system, context):
            self.initializations += 1

        def compute(self, system, context, diagnostics=False):
            self.calls += 1
            return InteractionResult()

        def state_dict(self):
            return dict(initializations=self.initializations, calls=self.calls)

        def load_state_dict(self, state):
            self.initializations = state["initializations"]
            self.calls = state["calls"]

    def build():
        system = _system({"a": 0.0})
        interaction = StatefulForce()
        system.add_interaction(interaction)
        return AssemblySimulation(system, options=_options()), interaction

    original, first = build()
    original.step()
    assert first.initializations == 1 and first.calls == 2
    path = tmp_path/"restart.pt"
    original.save_restart(path)
    restored, second = build()
    restored.load_restart(path)
    restored.step()
    assert second.initializations == 1
    assert second.calls == 4


def test_output_initial_checkpoint_and_final_time_table(tmp_path):
    output = tmp_path/"output"
    simulation = AssemblySimulation(_system({"a": 0.0}), options=_options(), output_dir=output)
    simulation.initialize()
    initial = torch.load(output/"restart.pt", map_location="cpu", weights_only=False)
    assert initial["time_ps"] == 0.0
    simulation.run(end_us=17.0/1.e6)
    final = torch.load(output/"restart.pt", map_location="cpu", weights_only=False)
    assert final["time_ps"] == 17.0
    import csv
    with (output/"frame_times.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert float(rows[0]["time_ps"]) == 0.0
    assert float(rows[-1]["time_ps"]) == 17.0
    assert (output/"trajectory.dcd").stat().st_size > 0
    assert (output/"final_structure.cif").is_file()
    assert (output/"final_structure.psf").is_file()
    assert (output/"load_vmd.tcl").is_file()


def test_mmcif_body_ids_survive_docking_and_rigidification(tmp_path):
    simulation = _bonding_simulation(three=True)
    simulation.output_dir = tmp_path / "output"
    simulation.run(end_us=40.0 / 1.e6)
    assert simulation.stats["dockings"] == 1
    assert ("a", "b") in simulation.clusters
    assert not simulation.active
    for name in ("system.cif", "final_structure.cif"):
        atoms = [line for line in (simulation.output_dir / name).read_text().splitlines()
                 if line.startswith("ATOM ")]
        assert [atom.split()[6] for atom in atoms] == ["0", "1", "2"]


def test_output_rejects_any_nonempty_directory(tmp_path):
    output = tmp_path/"output"
    output.mkdir()
    sentinel = output/"user-notes.txt"
    sentinel.write_text("retain me", encoding="utf-8")
    simulation = AssemblySimulation(_system({"a": 0.0}), options=_options(), output_dir=output)
    with pytest.raises(FileExistsError):
        simulation.initialize()
    assert sentinel.read_text(encoding="utf-8") == "retain me"
    assert not (output/"trajectory.dcd").exists()


def test_output_finalizes_even_if_observer_finish_raises(tmp_path):
    class FailingObserver:
        def on_start(self, simulation, context):
            pass

        def on_step(self, simulation, result):
            pass

        def on_finish(self, simulation):
            raise RuntimeError("observer finalization failed")

    output = tmp_path/"output"
    simulation = AssemblySimulation(_system({"a": 0.0}), options=_options(),
        output_dir=output, observers=[FailingObserver()])
    with pytest.raises(RuntimeError, match="observer finalization failed"):
        simulation.run(end_us=17.0/1.e6)
    final = torch.load(output/"restart.pt", map_location="cpu", weights_only=False)
    assert final["time_ps"] == 17.0
    assert (output/"summary.json").is_file()
    assert (output/"final_structure.cif").is_file()
    assert simulation._output.events.closed
    assert simulation._output.log.closed
    assert simulation._output.frames.closed


def test_resume_writes_initial_checkpoint_at_saved_physical_time(tmp_path):
    original = _mc_simulation()
    original.step()
    path = tmp_path/"original.pt"
    original.save_restart(path)
    output = tmp_path/"resumed"
    restored = AssemblySimulation(_system({"a": 0.0, "b": 20.0}, brownian=True),
                                 options=_options(), output_dir=output)
    restored.load_restart(path)
    restored.initialize()
    initial = torch.load(output/"restart.pt", map_location="cpu", weights_only=False)
    assert initial["time_ps"] == 10.0
    assert initial["stats"] == original.stats
    for name in ("a", "b"):
        torch.testing.assert_close(initial["bodies"][name]["c"],
                                   original.system.bodies[name].state.c, rtol=0, atol=0)
    restored.finish()


def test_step_callback_error_saves_error_summary_and_latest_state(tmp_path):
    import json
    output = tmp_path/"output"
    simulation = AssemblySimulation(_system({"a": 0.0}), options=_options(), output_dir=output)

    def fail(result):
        raise RuntimeError("application callback failed")

    with pytest.raises(RuntimeError, match="application callback failed"):
        simulation.run(end_us=20.0/1.e6, callback=fail)
    summary = json.loads((output/"summary.json").read_text(encoding="utf-8"))
    assert summary["reason"] == "error"
    assert summary["time_ps"] == 10.0
    checkpoint = torch.load(output/"restart.pt", map_location="cpu", weights_only=False)
    assert checkpoint["time_ps"] == 10.0
    events = [json.loads(line) for line in (output/"events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["event"] == "error" and row["message"] == "application callback failed" for row in events)


def test_mid_macro_failure_does_not_overwrite_valid_checkpoint(tmp_path):
    system = _system({"a": 0.0})
    calls = []
    def fails_during_second_fine_step(system, context, diagnostics):
        calls.append(context.time)
        if len(calls) == 2:
            raise RuntimeError("fine-step failure")
        return InteractionResult()
    item = FunctionalInteraction(fails_during_second_fine_step, name="test-force")
    item.config_key = "failure-test-v1"
    system.add_interaction(item)
    simulation = AssemblySimulation(system, options=_options(), output_dir=tmp_path/"run")
    simulation.initialize()
    checkpoint = tmp_path/"run"/"restart.pt"
    previous = checkpoint.read_bytes()
    with pytest.raises(RuntimeError, match="fine-step failure"):
        simulation.run(end_us=100/1.e6)
    assert not simulation.progress()["state_consistent"]
    assert checkpoint.read_bytes() == previous
    import json
    summary = json.loads((tmp_path/"run"/"summary.json").read_text())
    assert summary["reason"] == "error" and summary["checkpoint_preserved"]
    with pytest.raises(RuntimeError, match="incomplete failed step"):
        simulation.save_restart(tmp_path/"invalid.pt")


def test_restart_can_change_only_the_viewer_publication_policy(tmp_path):
    original = _mc_simulation()
    original.step()
    path = tmp_path/"restart.pt"
    original.save_restart(path)
    resumed = AssemblySimulation(_system({"a": 0.0, "b": 20.0}, brownian=True),
        options=_options(dcd_publish_min_interval_s=600.0, dcd_copy_budget_fraction=0.01))
    resumed.load_restart(path)
    original.step()
    resumed.step()
    assert resumed.time_ps == original.time_ps
    for name in original.system.bodies:
        for field in ("q", "R", "c"):
            torch.testing.assert_close(getattr(resumed.system.bodies[name].state, field),
                getattr(original.system.bodies[name].state, field), rtol=0, atol=0)
