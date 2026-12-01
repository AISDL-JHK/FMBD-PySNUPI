"""Different body models must retain their own geometry, modes and mobility."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from FMBD import Body, BodyModel, BodyState, DynamicsOptions, FMBDSystem
from FMBD.assembly import AssemblyOptions, AssemblySimulation, BindingSite, DockingRule, PotentialInteraction
from FMBD.math.so3 import skew


def _model(nodes, modes, resistance, *, dtype=torch.float64):
    kbt = .013806504 * 300.
    x = torch.zeros((nodes, 3), dtype=dtype)
    x[:, 1] = torch.arange(nodes, dtype=dtype) * .2
    phi = torch.zeros((nodes, 6, modes), dtype=dtype)
    for mode in range(modes):
        phi[:, mode % 3, mode] = torch.arange(1, nodes + 1, dtype=dtype) * .05
    stiffness = torch.diag(torch.arange(1, modes + 1, dtype=dtype))
    gamma = torch.eye(modes, dtype=dtype) * 1.e4
    mu = torch.eye(modes, dtype=dtype) / 1.e4
    noise = torch.eye(modes, dtype=dtype) * (2*kbt*1.e4)**.5
    z = torch.diag(torch.arange(1, 7, dtype=dtype) * resistance)
    model = BodyModel(
        name=f'heterogeneous-{nodes}-{modes}-{resistance}', X=x,
        Q0=torch.eye(3, dtype=dtype).expand(nodes, 3, 3).clone(),
        phi=phi.reshape(6*nodes, modes), phi_pos=phi[:, :3].contiguous(),
        phi_rot=phi[:, 3:].contiguous(), K=stiffness, Gamma=gamma, mu=mu,
        S=noise, Bq=mu@noise, Z_rigid=z, mu_rigid=torch.linalg.inv(z),
        S_rigid=torch.linalg.cholesky(2*kbt*z),
        rigid_reference_center=torch.zeros(3, dtype=dtype),
        connectivity=np.column_stack((np.arange(nodes-1), np.arange(1, nodes))),
    )
    model._validate()
    return model


def _build(*, mixed=False, brownian=False, output_dir=None):
    system = FMBDSystem()
    for name, nodes, modes, resistance, center in (
        ('a', 2, 1, 1.e6, 0.), ('b', 3, 2, 2.e6, 1. if mixed else 20.),
        ('c', 4, 3, 3.e6, 40.),
    ):
        model = _model(nodes, modes, resistance)
        state = BodyState.at_reference(model, c=model.X.new_tensor([center, 0., 0.]))
        state.q[:] = .01
        system.add_body(name, Body(model, state, dynamics=DynamicsOptions(
            pose_brownian=brownian, modal_brownian=brownian)))
    if mixed:
        # A zero finite-range potential isolates exact internal relaxation while
        # exercising the same near-field routing/projection contract as a force.
        def energy(geometry, context):
            return geometry.displacement('a', 0, 'b', 0).square().sum() * 0.
        system.add_interaction(PotentialInteraction(energy,
            config_key='heterogeneous-zero-force-v1', affected_body_ids=('a', 'b'),
            interaction_range_nm=4.))
    return AssemblySimulation(system,
        options=AssemblyOptions(box_nm=100., seed=617), output_dir=output_dir)


def _assert_equal(a, b):
    assert a.time_ps == b.time_ps and a.stats == b.stats
    assert a.active_groups == b.active_groups
    for name in a.system.bodies:
        for field in ('q', 'R', 'c'):
            torch.testing.assert_close(getattr(a.system.bodies[name].state, field),
                getattr(b.system.bodies[name].state, field), rtol=0, atol=0)
    torch.testing.assert_close(a.generator.get_state(), b.generator.get_state(), rtol=0, atol=0)


def test_heterogeneous_singleton_mc_uses_each_body_resistance_and_freezes_modes():
    sim = _build(brownian=True)
    q = {name: body.state.q.clone() for name, body in sim.system.bodies.items()}
    sim.initialize()
    for names, cluster in sim._clusters.items():
        model = sim.system.bodies[names[0]].model
        torch.testing.assert_close(cluster.diffusion, sim.options.kBT*model.mu_rigid)
    before = {name: body.state.c.clone() for name, body in sim.system.bodies.items()}
    result = sim.step()
    assert result.phase == 'mc' and sim.stats['mc_attempts'] == sim.stats['mc_accepted'] == 3
    for name, body in sim.system.bodies.items():
        torch.testing.assert_close(body.state.q, q[name], rtol=0, atol=0)
        assert not torch.equal(body.state.c, before[name])


def test_heterogeneous_mixed_step_preserves_sizes_and_exact_linear_relaxation():
    sim = _build(mixed=True)
    initial = {name: body.state.q.clone() for name, body in sim.system.bodies.items()}
    result = sim.step()
    assert result.phase == 'mixed' and sim.active == {'a', 'b'}
    assert sim.stats['fmbd_steps'] == 2 and sim.stats['fmbd_body_steps'] == 4
    assert sim.time_ps == 10. and sim.stats['mc_attempts'] == 1
    for name in ('a', 'b'):
        body = sim.system.bodies[name]
        expected = initial[name] * (1.-5.*torch.diagonal(body.model.K)/1.e4)**2
        torch.testing.assert_close(body.state.q, expected, rtol=1.e-14, atol=1.e-16)
        assert body.reconstruction.x.shape == (body.model.n_node, 3)
    torch.testing.assert_close(sim.system.bodies['c'].state.q, initial['c'], rtol=0, atol=0)


def test_heterogeneous_mixed_batch_matches_scalar_noise_order_and_dynamics():
    batched = _build(mixed=True, brownian=True)
    scalar = _build(mixed=True, brownian=True)
    scalar.system.batch_bodies = False
    for _ in range(4):
        batched.step(); scalar.step()
    assert batched.stats == scalar.stats and batched.active_groups == scalar.active_groups
    for name, body in batched.system.bodies.items():
        for field in ('q', 'R', 'c'):
            torch.testing.assert_close(getattr(body.state, field),
                getattr(scalar.system.bodies[name].state, field), rtol=1.e-13, atol=1.e-14)
    torch.testing.assert_close(batched.generator.get_state(), scalar.generator.get_state(), rtol=0, atol=0)


def test_heterogeneous_docked_cluster_uses_both_resistances_and_preserves_shape():
    built = _build(mixed=True, brownian=True)
    system = built.system
    system.bodies.pop('c')
    system.interactions.clear()
    sites = (BindingSite('ar', 'a', (0,), 'R'), BindingSite('bl', 'b', (0,), 'L'))
    sim = AssemblySimulation(system, binding_sites=sites,
        docking_rules=(DockingRule('R', 'L', docked_nm=1.5, capture_nm=2., dwell_ns=0.),),
        options=AssemblyOptions(box_nm=100., seed=617, post_dock_relaxation_ns=0.))
    sim.step()
    assert sim.clusters == (('a', 'b'),) and not sim.active
    cluster = sim._clusters[('a', 'b')]
    resistance = torch.zeros((6, 6), dtype=torch.float64)
    for body in system.bodies.values():
        rotation = torch.block_diag(body.state.R, body.state.R)
        shift = torch.eye(6, dtype=torch.float64)
        shift[:3, 3:] = -skew(body.state.c-cluster.center)
        resistance += shift.T@rotation@body.model.Z_rigid@rotation.T@shift
    torch.testing.assert_close(cluster.diffusion, sim.options.kBT*torch.linalg.inv(resistance))
    q = {name: body.state.q.clone() for name, body in system.bodies.items()}
    before = torch.cdist(system.bodies['a'].reconstruction.x, system.bodies['b'].reconstruction.x)
    result = sim.step()
    assert result.phase == 'mc'
    for name, body in system.bodies.items():
        torch.testing.assert_close(body.state.q, q[name], rtol=0, atol=0)
    torch.testing.assert_close(torch.cdist(system.bodies['a'].reconstruction.x,
        system.bodies['b'].reconstruction.x), before, rtol=1.e-13, atol=1.e-14)


@pytest.mark.parametrize('mixed', [False, True])
def test_heterogeneous_restart_preserves_rng_and_states(tmp_path, mixed):
    original = _build(mixed=mixed, brownian=True)
    for _ in range(3): original.step()
    path = tmp_path/'heterogeneous.pt'
    original.save_restart(path)
    restored = _build(mixed=mixed, brownian=True)
    restored.load_restart(path)
    for _ in range(4): original.step(); restored.step()
    _assert_equal(original, restored)


def test_heterogeneous_restart_rejects_changed_second_model_before_mutation(tmp_path):
    original = _build(mixed=True, brownian=True)
    original.step()
    path = tmp_path/'heterogeneous.pt'
    original.save_restart(path)
    restored = _build(mixed=True, brownian=True)
    body = restored.system.bodies['b']
    body.model = replace(body.model, K=body.model.K*1.01)
    before = body.state.q.clone()
    with pytest.raises(ValueError, match='checkpoint model'):
        restored.load_restart(path)
    torch.testing.assert_close(body.state.q, before, rtol=0, atol=0)
    assert restored.time_ps == 0.


def test_heterogeneous_output_uses_total_node_count(tmp_path):
    sim = _build(mixed=True, output_dir=tmp_path/'run')
    sim.step()
    sim.finish()
    atoms = [line for line in (tmp_path/'run'/'system.pdb').read_text().splitlines()
             if line.startswith(('ATOM  ', 'HETATM'))]
    assert len(atoms) == 2+3+4
    assert (tmp_path/'run'/'trajectory.dcd').is_file()
    assert (tmp_path/'run'/'restart.pt').is_file()


def test_heterogeneous_models_must_share_floating_dtype():
    sim = _build()
    body = sim.system.bodies['b']
    body.model = _model(3, 2, 2.e6, dtype=torch.float32)
    body.state = BodyState.at_reference(body.model)
    with pytest.raises(ValueError, match='share a device and floating dtype'):
        AssemblySimulation(sim.system)


def test_heterogeneous_models_must_share_device_without_requiring_cuda():
    sim = _build()
    body = sim.system.bodies['b']
    body.model = BodyModel.from_dict(body.model.to_dict(), device='meta')
    body.state = BodyState.at_reference(body.model)
    with pytest.raises(ValueError, match='share a device and floating dtype'):
        AssemblySimulation(sim.system)


def test_residual_ou_is_rejected_on_any_heterogeneous_model():
    sim = _build()
    body = sim.system.bodies['b']
    body.model = replace(body.model,
        respod_psi=torch.zeros((18, 1), dtype=torch.float64),
        respod_ou_rho=torch.tensor([.9], dtype=torch.float64),
        respod_ou_sigma=torch.ones(1, dtype=torch.float64), closure_dt_ps=5.)
    body.state = BodyState.at_reference(body.model)
    with pytest.raises(ValueError, match='NMA without OU'):
        AssemblySimulation(sim.system)
