"""CPU reference tests for conservative user potential adapters."""
from types import SimpleNamespace

import pytest
import torch

from FMBD.assembly.potentials import MorsePairPotential, PotentialGeometry, PotentialInteraction
from FMBD.core.forces import GeneralizedForce, NodalWrench
from FMBD.interaction.base import InteractionResult
from FMBD.math.so3 import exp_so3


def _system(xa=(0., 0., 0.), xb=(2., 0., 0.)):
    def body(values):
        x = torch.tensor([values], dtype=torch.float64)
        Q = torch.eye(3, dtype=x.dtype)[None].clone()
        return SimpleNamespace(model=SimpleNamespace(n_node=1, n_mode=0, X=x),
                               reconstruction=SimpleNamespace(x=x, Qglobal=Q, xrel=x))
    return SimpleNamespace(bodies={'a': body(xa), 'b': body(xb)})


def _context(box=None):
    return SimpleNamespace(step=0, time=0., dt=5., environment={} if box is None else {'box_nm': box})


def _pair(geometry, context):
    delta = geometry.displacement('a', 0, 'b', 0)
    return 1.5 * delta.square().sum()


def test_autograd_force_matches_energy_and_does_not_modify_geometry():
    system, context = _system(), _context()
    original = {name: (body.reconstruction.x.clone(), body.reconstruction.Qglobal.clone())
                for name, body in system.bodies.items()}
    interaction = PotentialInteraction(_pair, config_key='spring3-v1', affected_body_ids=('a', 'b'))
    interaction.initialize(system, context)
    with torch.no_grad():
        result = interaction.compute(system, context, diagnostics=True)
    torch.testing.assert_close(result.energy, torch.tensor(6., dtype=torch.float64))
    torch.testing.assert_close(result.nodal_wrenches['a'].force, torch.tensor([[6., 0., 0.]], dtype=torch.float64))
    torch.testing.assert_close(result.nodal_wrenches['b'].force, -result.nodal_wrenches['a'].force)
    assert not result.nodal_wrenches['a'].force.requires_grad
    for name, body in system.bodies.items():
        torch.testing.assert_close(body.reconstruction.x, original[name][0])
        torch.testing.assert_close(body.reconstruction.Qglobal, original[name][1])
        torch.testing.assert_close(result.nodal_wrenches[name].moment, torch.zeros((1, 3), dtype=torch.float64))
        assert not body.reconstruction.x.requires_grad
    assert interaction.compute(system, context).energy is None
    torch.testing.assert_close(interaction.energy(system, context), result.energy)


def test_orientation_gradient_is_spatial_node_moment():
    system, context = _system(), _context()
    Q = exp_so3(torch.tensor([.35, -.6, .2], dtype=torch.float64))
    system.bodies['a'].reconstruction.Qglobal[0] = Q
    target = torch.tensor([.2, .9, -.3], dtype=torch.float64)
    def orient(geometry, context):
        return -2.7 * torch.dot(geometry.orientations['a'][0, :, 0], target)
    interaction = PotentialInteraction(orient, config_key='oriented-v1', affected_body_ids=('a',))
    result = interaction.compute(system, context)
    expected = 2.7 * torch.linalg.cross(Q[:, 0], target)
    torch.testing.assert_close(result.nodal_wrenches['a'].moment[0], expected)
    torch.testing.assert_close(result.nodal_wrenches['a'].force, torch.zeros((1, 3), dtype=torch.float64))
    # A finite spatial rotation checks both sign and world/local convention.
    direction = torch.tensor([.4, -.2, .7], dtype=torch.float64)
    eps = 1e-6
    old = Q.clone()
    system.bodies['a'].reconstruction.Qglobal[0] = exp_so3(eps * direction) @ old
    plus = interaction.energy(system, context)
    system.bodies['a'].reconstruction.Qglobal[0] = exp_so3(-eps * direction) @ old
    minus = interaction.energy(system, context)
    torch.testing.assert_close((plus-minus)/(2*eps), -torch.dot(expected, direction), atol=1e-9, rtol=1e-8)


def test_minimum_image_energy_and_force_match():
    system = _system((.2, 0., 0.), (9.7, 0., 0.))
    interaction = PotentialInteraction(_pair, config_key='periodic-spring', affected_body_ids=('a', 'b'))
    result = interaction.compute(system, _context([10., 12., 14.]), diagnostics=True)
    torch.testing.assert_close(result.energy, torch.tensor(.375, dtype=torch.float64))
    torch.testing.assert_close(result.nodal_wrenches['a'].force[0], torch.tensor([-1.5, 0., 0.], dtype=torch.float64))
    scalar = interaction.energy(system, _context(10.))
    torch.testing.assert_close(scalar, result.energy)


@pytest.mark.parametrize('box', [0., -1., float('inf'), [1., 2.], [1., 2., -3.]])
def test_bad_periodic_box_is_rejected(box):
    geometry = PotentialGeometry({}, {}, box)
    with pytest.raises(ValueError):
        geometry.minimum_image(torch.ones(3, dtype=torch.float64))


def test_analytic_callback_uses_authoritative_energy_and_validates_scope():
    system, context = _system(), _context()
    def forces(geometry, context):
        delta = geometry.displacement('a', 0, 'b', 0)
        zeros = torch.zeros_like(geometry.positions['a'])
        return InteractionResult(
            nodal_wrenches={'a': NodalWrench(3*delta[None], zeros), 'b': NodalWrench(-3*delta[None], zeros)},
            energy=torch.tensor(-999., dtype=torch.float64), diagnostics={'analytic': True})
    analytic = PotentialInteraction(_pair, force_fn=forces, config_key='analytic', affected_body_ids=('a', 'b'))
    automatic = PotentialInteraction(_pair, config_key='automatic')
    result = analytic.compute(system, context, diagnostics=True)
    reference = automatic.compute(system, context, diagnostics=True)
    torch.testing.assert_close(result.energy, reference.energy)
    for name in ('a', 'b'):
        torch.testing.assert_close(result.nodal_wrenches[name].force, reference.nodal_wrenches[name].force)
    assert result.diagnostics == {'analytic': True}
    assert analytic.compute(system, context).energy is None
    assert analytic.compute(system, context).diagnostics == {}


def test_analytic_generalized_forces_are_supported():
    system = _system()
    def energy(geometry, context):
        return -geometry.positions['a'][0, 0]
    def forces(geometry, context):
        x = geometry.positions['a']
        return InteractionResult(generalized_forces={'a': GeneralizedForce(
            x.new_tensor([1., 0., 0.]), x.new_zeros(3), x.new_zeros(0))})
    interaction = PotentialInteraction(energy, force_fn=forces, config_key='direct', affected_body_ids=('a',))
    result = interaction.compute(system, _context())
    assert not result.nodal_wrenches
    torch.testing.assert_close(result.generalized_forces['a'].translation,
                               torch.tensor([1., 0., 0.], dtype=torch.float64))


@pytest.mark.parametrize('value,error', [(1., TypeError), (torch.ones(2, dtype=torch.float64), TypeError),
                                        (torch.tensor(float('nan'), dtype=torch.float64), ValueError),
                                        (torch.tensor(1., dtype=torch.float32), ValueError)])
def test_invalid_energy_contract_is_rejected(value, error):
    interaction = PotentialInteraction(lambda geometry, context: value, config_key='invalid')
    with pytest.raises(error):
        interaction.energy(_system(), _context())
    with pytest.raises(error):
        interaction.compute(_system(), _context())


def test_constant_energy_and_outer_inference_mode_are_supported():
    interaction = PotentialInteraction(lambda geometry, context: geometry.positions['a'].new_tensor(4.), config_key='constant')
    with torch.inference_mode():
        result = interaction.compute(_system(), _context(), diagnostics=True)
    for wrench in result.nodal_wrenches.values():
        torch.testing.assert_close(wrench.force, torch.zeros_like(wrench.force))
        torch.testing.assert_close(wrench.moment, torch.zeros_like(wrench.moment))
    assert result.energy.item() == 4.


@pytest.mark.parametrize('kwargs,error', [
    ({'config_key': ''}, ValueError), ({'affected_body_ids': 'a'}, TypeError),
    ({'affected_body_ids': ()}, ValueError), ({'affected_body_ids': ('a', 'a')}, ValueError),
    ({'interaction_range_nm': -1.}, ValueError), ({'interaction_range_nm': float('inf')}, ValueError),
])
def test_invalid_metadata_is_rejected(kwargs, error):
    with pytest.raises(error):
        PotentialInteraction(_pair, **{'config_key': 'metadata', **kwargs})


def test_unreconstructed_and_missing_bodies_are_rejected():
    interaction = PotentialInteraction(_pair, config_key='scope', affected_body_ids=('missing',))
    with pytest.raises(KeyError):
        interaction.initialize(_system(), _context())
    system = _system()
    system.bodies['a'].reconstruction = None
    interaction = PotentialInteraction(_pair, config_key='scope')
    with pytest.raises(RuntimeError):
        interaction.energy(system, _context())


def test_bad_analytic_force_shapes_and_unlisted_body_are_rejected():
    zeros = torch.zeros((1, 3), dtype=torch.float64)
    for wrench, error in (({'b': NodalWrench(zeros, zeros)}, KeyError),
                          ({'a': NodalWrench(zeros[0], zeros)}, ValueError)):
        interaction = PotentialInteraction(lambda geometry, context: geometry.positions['a'].sum(),
                                            force_fn=lambda geometry, context: wrench,
                                            config_key='invalid-force', affected_body_ids=('a',))
        with pytest.raises(error):
            interaction.compute(_system(), _context())


def test_callback_state_round_trip_and_identity_validation():
    class StatefulEnergy:
        def __init__(self): self.scale = 3.
        def __call__(self, geometry, context): return self.scale * _pair(geometry, context)
        def state_dict(self): return {'scale': self.scale}
        def load_state_dict(self, state): self.scale = state['scale']
    callback = StatefulEnergy()
    original = PotentialInteraction(callback, config_key='stateful-v1')
    saved = original.state_dict()
    callback.scale = 8.
    restored_callback = StatefulEnergy()
    restored = PotentialInteraction(restored_callback, config_key='stateful-v1')
    restored.load_state_dict(saved)
    assert restored_callback.scale == 3.
    wrong = PotentialInteraction(restored_callback, config_key='stateful-v2')
    with pytest.raises(ValueError, match='config_key'):
        wrong.load_state_dict(saved)
    stateless = PotentialInteraction(_pair, config_key='stateful-v1')
    with pytest.raises(ValueError, match='cannot restore'):
        stateless.load_state_dict(saved)


def test_morse_pair_sample_matches_radial_derivative_and_cutoff():
    interaction = MorsePairPotential('a', 0, 'b', 0, epsilon_pn_nm=4., inverse_width_per_nm=2.,
                                      equilibrium_distance_nm=.5, cutoff_nm=3.)
    assert interaction.conservative and interaction.affected_body_ids == ('a', 'b')
    assert interaction.interaction_range_nm == 3.
    system = _system(xb=(.9, 0., 0.))
    interaction.initialize(system, _context())
    result = interaction.compute(system, _context(), diagnostics=True)
    z = torch.exp(torch.tensor(-.8, dtype=torch.float64))
    expected = 16. * (z-z*z)
    torch.testing.assert_close(result.nodal_wrenches['a'].force[0, 0], expected)
    torch.testing.assert_close(result.nodal_wrenches['b'].force, -result.nodal_wrenches['a'].force)
    outside = interaction.compute(_system(xb=(3.1, 0., 0.)), _context(), diagnostics=True)
    assert outside.energy.item() == 0.
    assert not torch.count_nonzero(outside.nodal_wrenches['a'].force)
    at_equilibrium = interaction.compute(_system(xb=(.5, 0., 0.)), _context())
    assert not torch.count_nonzero(at_equilibrium.nodal_wrenches['a'].force)


def test_morse_untruncated_is_not_finitely_local_and_node_bounds_are_checked():
    interaction = MorsePairPotential('a', 2, 'b', 0, epsilon_pn_nm=1., inverse_width_per_nm=1., equilibrium_distance_nm=1.)
    assert interaction.interaction_range_nm is None
    with pytest.raises(IndexError):
        interaction.initialize(_system(), _context())
