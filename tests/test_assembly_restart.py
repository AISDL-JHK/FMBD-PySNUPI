"""Checkpoint continuity for RNG topology and existing FMBD reference frames."""
import numpy as np
import pytest
import torch

from FMBD import (Body, BodyModel, BodyState, DynamicsOptions, FMBDSystem,
                  IntegratorOptions, OverdampedFMBDIntegrator,
                  CollectiveAxialTorsionInteraction, EulerBernoulliBeamInteraction)
from FMBD.assembly import AssemblyOptions, AssemblySimulation, PotentialInteraction
from FMBD.assembly import restart
from FMBD.math.so3 import exp_so3


def _model():
    dtype = torch.float64
    z = torch.eye(6, dtype=dtype)*1.e6
    kbt = .013806504*300
    return BodyModel(
        name='assembly-restart-point', X=torch.zeros((1, 3), dtype=dtype),
        Q0=torch.eye(3, dtype=dtype)[None], phi=torch.zeros((6, 0), dtype=dtype),
        phi_pos=torch.zeros((1, 3, 0), dtype=dtype), phi_rot=torch.zeros((1, 3, 0), dtype=dtype),
        K=torch.zeros((0, 0), dtype=dtype), Gamma=torch.zeros((0, 0), dtype=dtype),
        mu=torch.zeros((0, 0), dtype=dtype), S=torch.zeros((0, 0), dtype=dtype),
        Bq=torch.zeros((0, 0), dtype=dtype), Z_rigid=z, mu_rigid=torch.linalg.inv(z),
        S_rigid=torch.linalg.cholesky(2*kbt*z), rigid_reference_center=torch.zeros(3, dtype=dtype),
        connectivity=np.empty((0, 2), dtype=np.int64))


def _build(kind='mixed', *, separate_rng=False):
    model = _model()
    system = FMBDSystem()
    for name, x in (('a', 0.), ('b', 1.), ('c', 30.)):
        system.add_body(name, Body(model, BodyState.at_reference(model, c=model.X.new_tensor([x, 0., 0.])),
                                  dynamics=DynamicsOptions(pose_brownian=True, modal_brownian=False)))
    if kind == 'mixed':
        def energy(geometry, context):
            d = geometry.displacement('a', 0, 'b', 0)
            return -torch.clamp(1-d.square().sum()/16., min=0.)**2
        system.add_interaction(PotentialInteraction(energy, config_key='compact16-v1',
                               affected_body_ids=('a', 'b'), interaction_range_nm=4.))
    elif kind == 'torsion':
        interaction = CollectiveAxialTorsionInteraction('a', 'b', model.X.new_tensor([0., 0., 1.]), 3.)
        interaction.config_key = 'torsion3-global-z-v1'
        system.add_interaction(interaction)
    elif kind == 'beam':
        interaction = EulerBernoulliBeamInteraction('a', 'b', [(0, 0)], EA=2., EI1=1., EI2=1., GJ=1.)
        interaction.config_key = 'one-beam-v1'
        system.add_interaction(interaction)
    options = AssemblyOptions(box_nm=100., seed=42)
    integrator = None
    if separate_rng:
        integrator = OverdampedFMBDIntegrator(options.dt_fmbd_ps,
            IntegratorOptions(scheme='euler_brownian', internal_scheme='nma'),
            generator=torch.Generator(device='cpu').manual_seed(99))
    return AssemblySimulation(system, options=options, integrator=integrator)


def _assert_same_state(original, restored):
    assert original.time_ps == restored.time_ps
    assert original.stats == restored.stats
    assert original.active_groups == restored.active_groups
    for name, body in original.system.bodies.items():
        other = restored.system.bodies[name]
        for field in ('q', 'R', 'c'):
            torch.testing.assert_close(getattr(body.state, field), getattr(other.state, field), rtol=0, atol=0)
    torch.testing.assert_close(original.generator.get_state(), restored.generator.get_state(), rtol=0, atol=0)
    torch.testing.assert_close(original.integrator.generator.get_state(), restored.integrator.generator.get_state(), rtol=0, atol=0)


@pytest.mark.parametrize('separate_rng', [False, True])
def test_restart_preserves_mixed_rng_streams_exactly(tmp_path, separate_rng):
    original = _build(separate_rng=separate_rng)
    for _ in range(3): original.step()
    path = tmp_path/'restart.pt'
    original.save_restart(path)
    for _ in range(4): original.step()
    restored = _build(separate_rng=separate_rng)
    restored.load_restart(path)
    for _ in range(4): restored.step()
    _assert_same_state(original, restored)


@pytest.mark.parametrize('separate_rng', [False, True])
def test_restart_rejects_changed_rng_sharing_topology(tmp_path, separate_rng):
    original = _build(separate_rng=separate_rng)
    original.step()
    path = tmp_path/'restart.pt'
    original.save_restart(path)
    restored = _build(separate_rng=not separate_rng)
    with pytest.raises(ValueError, match='RNG topology/device'):
        restored.load_restart(path)
    assert restored.time_ps == 0.


def test_restart_preserves_existing_torsion_reference_and_continuation(tmp_path):
    original = _build('torsion')
    original.initialize()
    original.system.bodies['b'].state.R = exp_so3(torch.tensor([0., 0., .4], dtype=torch.float64))
    original.system.reconstruct_all()
    original.step()
    interaction = original.system.interactions[0]
    before = interaction.compute(original.system, original._context(), diagnostics=True)
    assert torch.linalg.vector_norm(before.generalized_forces['a'].rotation) > 1.
    path = tmp_path/'restart.pt'
    original.save_restart(path)
    restored = _build('torsion')
    restored.load_restart(path)
    other = restored.system.interactions[0]
    torch.testing.assert_close(other._rotation_b0, interaction._rotation_b0, rtol=0, atol=0)
    after = other.compute(restored.system, restored._context(), diagnostics=True)
    torch.testing.assert_close(after.generalized_forces['a'].rotation,
                               before.generalized_forces['a'].rotation, rtol=0, atol=0)
    for _ in range(3):
        original.step(); restored.step()
    _assert_same_state(original, restored)


def test_restart_preserves_builtin_beam_dataclass_reference(tmp_path):
    original = _build('beam')
    original.initialize()
    interaction = original.system.interactions[0]
    interaction.compute(original.system, original._context())  # Capture the zero-strain initial frame.
    original.system.bodies['b'].state.c[0] = 1.2
    original.system.reconstruct_all()
    before = interaction.compute(original.system, original._context(), diagnostics=True)
    assert before.energy > 0.
    path = tmp_path/'restart.pt'
    original.save_restart(path)
    restored = _build('beam')
    restored.load_restart(path)
    other = restored.system.interactions[0]
    assert type(other._references) is type(interaction._references)
    assert other._references.node_a.dtype == torch.int64
    torch.testing.assert_close(other._references.length, interaction._references.length, rtol=0, atol=0)
    after = other.compute(restored.system, restored._context(), diagnostics=True)
    torch.testing.assert_close(after.energy, before.energy, rtol=0, atol=0)
    torch.testing.assert_close(after.nodal_wrenches['a'].force, before.nodal_wrenches['a'].force, rtol=0, atol=0)


def test_signature_hashes_a_shared_model_once_per_call(monkeypatch):
    simulation = _build()
    seen = []
    actual = restart._model_key
    def record(model):
        seen.append(model)
        return actual(model)
    monkeypatch.setattr(restart, '_model_key', record)
    first = restart.signature(simulation)
    assert len(seen) == 1
    assert first['rng'] == {'shared': True, 'mc_device_type': 'cpu', 'fmbd_device_type': 'cpu'}
    restart.signature(simulation)
    assert len(seen) == 2  # No stale fingerprint cache across checkpoint calls.


def test_restart_rejects_changed_body_registration_order_before_mutation(tmp_path):
    original = _build()
    original.step()
    path = tmp_path/'restart.pt'
    original.save_restart(path)
    restored = _build()
    restored.system.bodies = dict(reversed(tuple(restored.system.bodies.items())))
    before = {name: body.state.c.clone() for name, body in restored.system.bodies.items()}
    before_rng = restored.generator.get_state().clone()
    with pytest.raises(ValueError, match='body order'):
        restored.load_restart(path)
    assert restored.time_ps == 0.
    assert not restored._initialized
    for name, body in restored.system.bodies.items():
        torch.testing.assert_close(body.state.c, before[name], rtol=0, atol=0)
    torch.testing.assert_close(restored.generator.get_state(), before_rng, rtol=0, atol=0)
