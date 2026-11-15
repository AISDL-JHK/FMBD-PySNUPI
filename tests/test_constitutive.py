"""CPU contract tests; optional FE/CUDA backend is exercised separately."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from FMBD import (
    Body, BodyModel, BodyState, DynamicsOptions, FMBDSystem, IntegratorOptions,
    OverdampedFMBDIntegrator, PiecewiseProtocol, Simulation,
)
from FMBD.math.so3 import exp_so3


def make_model(seed=1, *, modes=2):
    dtype = torch.float64
    gen = torch.Generator().manual_seed(seed)
    phi = torch.randn((12, modes), dtype=dtype, generator=gen) * .02
    identity = torch.eye(modes, dtype=dtype)
    rigid = torch.eye(6, dtype=dtype)
    blocks = phi.reshape(2, 6, modes)
    return BodyModel(
        name=f'model-{seed}', X=torch.tensor([[0., 0., 0.], [1., 0., 0.]], dtype=dtype),
        Q0=rigid[:3, :3].repeat(2, 1, 1), phi=phi,
        phi_pos=blocks[:, :3], phi_rot=blocks[:, 3:], K=identity * (seed + 1),
        Gamma=identity, mu=identity, S=identity * .1, Bq=identity * .1,
        Z_rigid=rigid, mu_rigid=rigid, S_rigid=rigid * .1,
        rigid_reference_center=torch.zeros(3, dtype=dtype),
        connectivity=np.array([[0, 1]], dtype=np.int64),
    )


class CubicForce:
    def __init__(self, strength=3.):
        self.strength = strength
        self.validated = []
        self.calls = []

    def validate_model(self, model):
        self.validated.append(model)

    def force_batch(self, q, *, displacement=None, positions=None):
        self.calls.append((q.clone(), displacement.clone(), positions.clone()))
        return -self.strength * q ** 3

    def restart_signature(self):
        return {'law': 'quartic', 'strength': self.strength}


class CubicEnergy(CubicForce):
    def energy_batch(self, q, *, displacement=None, positions=None):
        return (self.strength / 4) * q.pow(4).sum(-1)


class StatefulForce(CubicForce):
    def __init__(self, strength=3.):
        super().__init__(strength)
        self.count = 0
        self.saves = 0
        self.loads = 0

    def force_batch(self, q, **kwargs):
        self.count += 1
        return super().force_batch(q, **kwargs)

    def state_dict(self):
        self.saves += 1
        return {'count': torch.tensor(self.count)}

    def load_state_dict(self, state):
        self.loads += 1
        self.count = int(state['count'])


def make_sim(models, mapping=None, *, batch=True, scheme='euler_brownian'):
    system = FMBDSystem(batch_bodies=batch)
    for index, model in enumerate(models):
        state = BodyState.at_reference(model)
        state.q += .1 * (index + 1)
        system.add_body(str(index), Body(model, state, dynamics=DynamicsOptions(
            pose_brownian=False, modal_brownian=True)))
    integrator = OverdampedFMBDIntegrator(.01, IntegratorOptions(
        scheme=scheme, batch_bodies=batch), generator=torch.Generator().manual_seed(63))
    return Simulation(system, PiecewiseProtocol(key='unused', schedule=[(0., 20)], dt=.01),
                      integrator, internal_force_model=mapping)


@pytest.mark.parametrize('batch', [False, True])
def test_selected_bodies_replace_linear_and_absent_energy_is_omitted(batch, monkeypatch):
    model = make_model()
    provider = CubicForce()
    sim = make_sim([model, model], {'0': provider}, batch=batch)
    sim.initialize()
    if batch:
        from FMBD.core.batching import BodyBatch
        original = BodyBatch.apply

        def checked(group, name, vectors):
            if name == 'K':
                assert group.names == ('1',)
            return original(group, name, vectors)

        monkeypatch.setattr(BodyBatch, 'apply', checked)
    else:
        import FMBD.simulation as module
        original = module.linear_reduced_force_and_energy

        def checked(body, **kwargs):
            assert body is sim.system.bodies['1']
            return original(body, **kwargs)

        monkeypatch.setattr(module, 'linear_reduced_force_and_energy', checked)
    forces, energies, _ = sim.evaluate_forces(sim.protocol.context(0), diagnostics=True)
    for name, body in sim.system.bodies.items():
        expected = -3 * body.state.q ** 3 if name == '0' else -model.K @ body.state.q
        torch.testing.assert_close(forces[name].modal, expected)
    assert 'body.0.strain' not in energies
    assert 'body.1.strain' in energies


def test_grouping_separates_models_and_providers_and_reuses_local_geometry():
    first, second = make_model(1), make_model(2)
    a, b = CubicEnergy(), CubicForce()
    sim = make_sim([first, first, second, second], {'0': a, '1': a, '2': a, '3': b})
    sim.system.bodies['1'].state.c += 20
    sim.system.bodies['1'].state.R = exp_so3(first.X.new_tensor([.4, -.2, .1]))
    sim.initialize()
    forces, energies, _ = sim.evaluate_forces(sim.protocol.context(0), diagnostics=True)
    assert [len(call[0]) for call in a.calls] == [2, 1]
    assert [len(call[0]) for call in b.calls] == [1]
    assert len(a.validated) == 2 and len(b.validated) == 1
    for row, name in enumerate(('0', '1')):
        body = sim.system.bodies[name]
        torch.testing.assert_close(a.calls[0][1][row], body.reconstruction.U)
        torch.testing.assert_close(a.calls[0][2][row], body.reconstruction.y)
        torch.testing.assert_close(energies[f'body.{name}.strain'], .75 * body.state.q.pow(4).sum())
    # Rigid pose cannot contaminate body-local constitutive geometry.
    body = sim.system.bodies['1']
    assert not torch.allclose(a.calls[0][2][1], body.reconstruction.x)
    assert 'body.3.strain' not in energies


def test_same_provider_is_batched_even_when_default_body_batching_is_disabled():
    model = make_model()
    provider = CubicForce()
    sim = make_sim([model, model], {'0': provider, '1': provider}, batch=False)
    sim.initialize()
    sim.evaluate_forces(sim.protocol.context(0))
    assert len(provider.calls) == 1 and provider.calls[0][0].shape == (2, 2)


@pytest.mark.parametrize('scheme', ['euler_brownian', 'midpoint_brownian'])
def test_custom_equivalent_law_preserves_seeded_integrator_updates(scheme):
    model = make_model()

    class Linear(CubicForce):
        def force_batch(self, q, **kwargs):
            return -(q @ model.K.T)

    baseline = make_sim([model, model], scheme=scheme)
    custom = make_sim([model, model], {'0': Linear(), '1': Linear()}, scheme=scheme)
    for step in range(3):
        baseline.step(step)
        custom.step(step)
    for name in baseline.system.bodies:
        a, b = baseline.system.bodies[name], custom.system.bodies[name]
        for key in ('q', 'R', 'c'):
            torch.testing.assert_close(getattr(a.state, key), getattr(b.state, key), rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('result,error', [
    ('shape', ValueError), ('dtype', ValueError), ('python', TypeError), ('raised', RuntimeError),
])
def test_invalid_provider_output_or_failure_never_falls_back(result, error):
    class Invalid(CubicForce):
        def force_batch(self, q, **kwargs):
            if result == 'shape':
                return q[0]
            if result == 'dtype':
                return q.float()
            if result == 'python':
                return q.tolist()
            raise RuntimeError('constitutive failed')

    sim = make_sim([make_model()], {'0': Invalid()})
    sim.initialize()
    with pytest.raises(error):
        sim.evaluate_forces(sim.protocol.context(0))


def test_registration_validates_body_ids_and_required_methods():
    with pytest.raises(ValueError, match='unknown bodies'):
        make_sim([make_model()], {'missing': CubicForce()})
    with pytest.raises(TypeError, match='validate_model'):
        make_sim([make_model()], {'0': object()})


def test_model_validation_error_is_propagated():
    class Mismatch(CubicForce):
        def validate_model(self, model):
            raise ValueError('basis signature differs')

    with pytest.raises(ValueError, match='basis signature'):
        make_sim([make_model()], {'0': Mismatch()})


def test_restart_restores_shared_provider_state_and_exact_next_step(tmp_path):
    model = make_model()
    provider = StatefulForce()
    source = make_sim([model, model], {'0': provider, '1': provider})
    source.step(0)
    checkpoint = tmp_path / 'restart.pt'
    source.save_restart(checkpoint)
    restored = StatefulForce()
    target = make_sim([model, model], {'0': restored, '1': restored})
    target.load_restart(checkpoint)
    assert provider.saves == 1 and restored.loads == 1 and restored.count == provider.count
    source.step(1)
    target.step(1)
    assert restored.count == provider.count
    for name in source.system.bodies:
        torch.testing.assert_close(source.system.bodies[name].state.q,
                                   target.system.bodies[name].state.q, rtol=0, atol=0)


@pytest.mark.parametrize('change', ['law', 'sharing', 'linear'])
def test_restart_refuses_constitutive_mismatch_before_state_mutation(tmp_path, change):
    model = make_model()
    provider = CubicForce()
    source = make_sim([model, model], {'0': provider, '1': provider})
    source.step(0)
    checkpoint = tmp_path / 'restart.pt'
    source.save_restart(checkpoint)
    if change == 'law':
        other = CubicForce(4.)
        mapping = {'0': other, '1': other}
    elif change == 'sharing':
        mapping = {'0': CubicForce(), '1': CubicForce()}
    else:
        mapping = {}
    target = make_sim([model, model], mapping)
    before = target.system.bodies['0'].state.q.clone()
    with pytest.raises(ValueError, match='internal force model'):
        target.load_restart(checkpoint)
    assert target._initialized is False
    torch.testing.assert_close(target.system.bodies['0'].state.q, before, rtol=0, atol=0)


def test_runtime_without_restart_identity_is_allowed_but_export_is_refused(tmp_path):
    class NoIdentity(CubicForce):
        restart_signature = None

    sim = make_sim([make_model()], {'0': NoIdentity()})
    sim.step(0)
    with pytest.raises(ValueError, match='restart_signature'):
        sim.save_restart(tmp_path / 'unsafe.pt')
    assert not (tmp_path / 'unsafe.pt').exists()


def test_old_linear_checkpoint_remains_compatible(tmp_path):
    model = make_model()
    source = make_sim([model])
    source.step(0)
    checkpoint = tmp_path / 'old.pt'
    source.save_restart(checkpoint)
    data = torch.load(checkpoint, weights_only=False)
    del data['internal_force_model']
    torch.save(data, checkpoint)
    target = make_sim([model])
    target.load_restart(checkpoint)
    torch.testing.assert_close(target.system.bodies['0'].state.q, source.system.bodies['0'].state.q)


def test_registration_change_revalidates_provider_and_new_model():
    first, second = make_model(), make_model(2)
    provider = CubicForce()
    sim = make_sim([first], {'0': provider})
    sim.initialize()
    assert len(provider.validated) == 1
    sim.evaluate_forces(sim.protocol.context(0))
    assert len(provider.validated) == 1
    sim.system.bodies['0'].model = second
    sim.system.reconstruct_all()
    sim.evaluate_forces(sim.protocol.context(0))
    assert len(provider.validated) == 2


@pytest.mark.parametrize('tensor_name', ['phi', 'X', 'Q0'])
def test_evaluate_forces_revalidates_and_rejects_inplace_geometry_mutation(tensor_name):
    model = make_model()

    class ValidatedSource(CubicForce):
        def __init__(self):
            super().__init__()
            self.reference = {name: getattr(model, name).clone() for name in ('phi', 'X', 'Q0')}

        def validate_model(self, candidate):
            super().validate_model(candidate)
            for name, reference in self.reference.items():
                if not torch.equal(getattr(candidate, name), reference):
                    raise ValueError('source geometry or basis changed')

    provider = ValidatedSource()
    sim = make_sim([model, model], {'0': provider, '1': provider})
    sim.initialize()
    sim.evaluate_forces(sim.protocol.context(0))
    assert len(provider.validated) == 1 and len(provider.calls) == 1
    getattr(model, tensor_name).add_(.01)
    with pytest.raises(ValueError, match='source geometry or basis changed'):
        sim.evaluate_forces(sim.protocol.context(0))
    assert len(provider.validated) == 2
    assert len(provider.calls) == 1  # Reject before any force callback executes.


def test_inference_geometry_without_version_counter_does_not_keep_validation_cache():
    model = make_model()
    with torch.inference_mode():
        phi = model.phi.clone()
    model = replace(model, phi=phi)
    provider = CubicForce()
    sim = make_sim([model], {'0': provider})
    sim.initialize()
    before = len(provider.validated)
    sim.evaluate_forces(sim.protocol.context(0))
    sim.evaluate_forces(sim.protocol.context(0))
    assert len(provider.validated) == before + 2
