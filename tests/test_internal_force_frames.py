"""Independent CPU checks for fixed bodies and failed midpoint force updates."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from FMBD import (
    Body, BodyModel, BodyState, DynamicsOptions, FMBDSystem,
    IntegratorOptions, OverdampedFMBDIntegrator, PiecewiseProtocol, Simulation,
)
from FMBD.math.so3 import exp_so3


def _model():
    dtype = torch.float64
    kbt = .013806504*300.0
    phi = torch.zeros((12, 1), dtype=dtype)
    phi[0, 0] = .2
    phi[7, 0] = -.3
    phi[4, 0] = .15
    phi[11, 0] = -.1
    gamma = torch.eye(1, dtype=dtype)*10.0
    mu = torch.eye(1, dtype=dtype)*.1
    sigma = torch.linalg.cholesky(2*kbt*gamma)
    z = torch.eye(6, dtype=dtype)*1000.0
    return BodyModel(
        name="constitutive-frame-test",
        X=torch.tensor([[1., 0., 0.], [0., 1., 0.]], dtype=dtype),
        Q0=torch.eye(3, dtype=dtype).expand(2, 3, 3).clone(),
        phi=phi, phi_pos=phi.reshape(2, 6, 1)[:, :3],
        phi_rot=phi.reshape(2, 6, 1)[:, 3:],
        K=torch.eye(1, dtype=dtype)*2., Gamma=gamma, mu=mu,
        S=sigma, Bq=mu@sigma, Z_rigid=z,
        mu_rigid=torch.linalg.inv(z), S_rigid=torch.linalg.cholesky(2*kbt*z),
        rigid_reference_center=torch.zeros(3, dtype=dtype),
        connectivity=np.array([[0, 1]], dtype=np.int64),
    )


class _CubicLaw:
    def validate_model(self, model):
        assert model.n_mode == 1

    def force_batch(self, q, *, displacement=None, positions=None):
        return -2*q-.1*q**3


def _build(model, *, fixed_body, scheme, provider=None):
    system = FMBDSystem()
    active = BodyState.at_reference(model,
        R=exp_so3(torch.tensor([.1, -.2, .05], dtype=torch.float64)),
        c=torch.tensor([2., -3., 4.], dtype=torch.float64))
    active.q[:] = .2
    system.add_body("active", Body(model, active))
    if fixed_body:
        fixed = BodyState.at_reference(model,
            R=exp_so3(torch.tensor([.3, .1, -.2], dtype=torch.float64)),
            c=torch.tensor([20., 10., -4.], dtype=torch.float64))
        fixed.q[:] = -.4
        # Its Brownian channels stay enabled deliberately: dynamic=False must
        # suppress both integration and RNG consumption for this body.
        system.add_body("fixed", Body(model, fixed, dynamic=False,
            dynamics=DynamicsOptions(pose_brownian=True, modal_brownian=True)))
    law = provider or _CubicLaw()
    protocol = PiecewiseProtocol("unused", [(0., 10)], dt=.05,
                                 temperature=300., kBT=.013806504*300.)
    integrator = OverdampedFMBDIntegrator(.05,
        IntegratorOptions(scheme=scheme, internal_scheme="nma"),
        generator=torch.Generator(device="cpu").manual_seed(994))
    return Simulation(system, protocol, integrator,
                      internal_force_model={name: law for name in system.bodies})


@pytest.mark.parametrize("scheme", ["euler_brownian", "midpoint_brownian"])
def test_registered_fixed_body_does_not_move_or_consume_noise(scheme):
    model = _model()
    with_fixed = _build(model, fixed_body=True, scheme=scheme)
    control = _build(model, fixed_body=False, scheme=scheme)
    fixed = with_fixed.system.bodies["fixed"]
    initial = {field: getattr(fixed.state, field).clone() for field in ("q", "R", "c")}
    for step in range(4):
        with_fixed.step(step)
        control.step(step)
    for field, value in initial.items():
        torch.testing.assert_close(getattr(fixed.state, field), value, rtol=0, atol=0)
    a = with_fixed.system.bodies["active"]
    b = control.system.bodies["active"]
    for field in ("q", "R", "c"):
        torch.testing.assert_close(getattr(a.state, field), getattr(b.state, field),
                                   rtol=2.e-12, atol=2.e-14)
    torch.testing.assert_close(with_fixed.integrator.generator.get_state(),
                               control.integrator.generator.get_state(), rtol=0, atol=0)


def test_midpoint_provider_error_restores_pose_modes_and_cached_geometry():
    class FailsAtMidpoint(_CubicLaw):
        def __init__(self):
            self.calls = 0
            self.midpoint_displacement = None

        def force_batch(self, q, *, displacement=None, positions=None):
            self.calls += 1
            if self.calls == 2:
                self.midpoint_displacement = displacement.detach().clone()
                raise RuntimeError("intentional constitutive midpoint error")
            return super().force_batch(q, displacement=displacement, positions=positions)

    provider = FailsAtMidpoint()
    simulation = _build(_model(), fixed_body=True,
                        scheme="midpoint_brownian", provider=provider)
    simulation.initialize()
    before = {}
    for name, body in simulation.system.bodies.items():
        before[name] = {
            "state": {field: getattr(body.state, field).clone() for field in ("q", "R", "c")},
            "U": body.reconstruction.U.clone(), "x": body.reconstruction.x.clone(),
            "y": body.reconstruction.y.clone(), "Qglobal": body.reconstruction.Qglobal.clone(),
        }
    with pytest.raises(RuntimeError, match="intentional constitutive midpoint error"):
        simulation.step(0)
    assert provider.calls == 2
    assert simulation.last_completed_step in (None, 0)
    assert not torch.equal(provider.midpoint_displacement[0], before["active"]["U"])
    for name, body in simulation.system.bodies.items():
        for field, value in before[name]["state"].items():
            torch.testing.assert_close(getattr(body.state, field), value, rtol=0, atol=0)
        for field in ("U", "x", "y", "Qglobal"):
            torch.testing.assert_close(getattr(body.reconstruction, field), before[name][field],
                                       rtol=0, atol=2.e-14)
