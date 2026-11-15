"""Optional independent CUDA regression; explicit local FE artifacts required.

Set FMBD_TEST_FMBD_DATA and FMBD_TEST_STATIC_RESULT to opt in. The reference
uses original PySNUPI force assembly and full-matrix rotation pullback.
"""
from dataclasses import replace
import os
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def source():
    artifact = os.environ.get("FMBD_TEST_FMBD_DATA")
    static = os.environ.get("FMBD_TEST_STATIC_RESULT")
    if not artifact or not static:
        pytest.skip("set FMBD_TEST_FMBD_DATA and FMBD_TEST_STATIC_RESULT for FE CUDA regression")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    cp = pytest.importorskip("cupy")
    pytest.importorskip("pysnupi")
    from FMBD import BodyModel, PySNUPIFixedPairInternalForce
    from pysnupi import load_static_result
    from pysnupi.gpu.geometry import rotation_matrices
    from pysnupi.gpu.mechanics import GPUMechanics
    from pysnupi.soft_debye_huckel import soft_debye_huckel_response_cuda
    from pysnupi.static.single_strand import SingleStrandLaw, SingleStrandResponse
    cp.cuda.Device(0).use()
    with open(artifact, "rb") as stream:
        data = pickle.load(stream)
    model = replace(BodyModel.from_fmbd_data(artifact, device="cuda:0", dtype=torch.float64),
                    respod_psi=None, respod_ou_rho=None, respod_ou_sigma=None, closure_dt_ps=None)
    provider = PySNUPIFixedPairInternalForce(artifact, static, device=0)
    provider.validate_model(model)
    fe, equilibrium = load_static_result(static)
    ref, soft = equilibrium.state, equilibrium.soft_debye_huckel
    n, m = fe.node_count, model.n_mode
    phi, X = cp.asarray(data["phi"]), cp.asarray(ref.positions)
    conn, triads = cp.asarray(fe.connectivity), cp.asarray(ref.element_endpoint_triads)
    props, empty = cp.asarray(ref.effective_element_properties), cp.empty((0, 2), dtype=cp.int64)
    pairs = cp.asarray(provider.fixed_pairs_host)
    mechanics = GPUMechanics(fe, device=0, dtype=np.float64)
    ss = fe.single_strand
    ids = np.asarray(ss.element_indices)
    law = None if not len(ids) else SingleStrandResponse(SingleStrandLaw(
        ids, fe.connectivity[ids], ss.contour_lengths, ss.axial_rigidity_low,
        ss.axial_rigidity_high, ss.axial_transition_slopes,
        ref.effective_element_properties[ids, 12], 1., 6*n), xp=cp)

    def raw(q):
        u = (phi@q).reshape(n, 6)
        x = X+u[:, :3]
        frames = rotation_matrices(u, device=0)[conn]@triads
        current = props if law is None else law.evaluate(x, props, tangent=False)[0]
        force = mechanics.forces(positions=x, endpoint_triads=frames, properties=current,
                                  stacking_pairs=empty, stacking_scale=0.).reshape(n, 6)
        if soft is not None:
            es, _ = soft_debye_huckel_response_cuda(cp, x, pairs,
                amplitude=float(fe.electrostatics.amplitude),
                debye_length=float(fe.electrostatics.debye_length), scale=float(ref.electrostatic_scale),
                switch_on=soft.switch_on, cutoff=soft.cutoff, soft_core_radius=soft.soft_core_radius,
                include_tangent=False, dtype=cp.float64)
            force = force+es.reshape(n, 6)
        return u, force

    f0 = raw(cp.zeros(m, dtype=cp.float64))[1].copy()

    def reference(q):
        u, force = raw(q)
        theta = u[:, 3:]
        s = cp.sum(theta*theta, axis=1)
        safe = cp.maximum(s, 1.e-30)
        angle = cp.sqrt(safe)
        a = cp.where(s < 1.e-6, .5-s/24+s*s/720, (1-cp.cos(angle))/safe)
        b = cp.where(s < 1.e-6, 1./6-s/120+s*s/5040, (angle-cp.sin(angle))/(safe*angle))
        cross = cp.zeros((n, 3, 3), dtype=cp.float64)
        cross[:, 0, 1], cross[:, 0, 2] = -theta[:, 2], theta[:, 1]
        cross[:, 1, 0], cross[:, 1, 2] = theta[:, 2], -theta[:, 0]
        cross[:, 2, 0], cross[:, 2, 1] = -theta[:, 1], theta[:, 0]
        J = cp.eye(3)[None]+a[:, None, None]*cross+b[:, None, None]*(cross@cross)
        pull = force-f0
        pull[:, 3:] = (J.transpose(0, 2, 1)@pull[:, 3:, None])[:, :, 0]
        return -(phi.T@pull.ravel())

    rng = np.random.default_rng(202611151950)
    chol = np.linalg.cholesky(np.asarray(data["K_r"]))
    # Mass-normalized q must be perturbed on a thermal scale, not by a raw 1e-4.
    states = .25*np.linalg.solve(chol.T, np.sqrt(.013806504*300)*rng.standard_normal((m, 8))).T
    return SimpleNamespace(cp=cp, model=model, provider=provider, reference=reference, states=states)


@pytest.mark.parametrize("batch", [1, 2, 8])
def test_batched_fe_force_matches_independent_original_assembly(source, batch):
    cp, model, provider = source.cp, source.model, source.provider
    q = torch.as_tensor(source.states[:batch], device="cuda:0", dtype=torch.float64)
    expected = cp.asnumpy(cp.stack([source.reference(cp.asarray(row)) for row in source.states[:batch]]))
    got = provider.force_batch(q)
    displacement = (q@model.phi.T).reshape(batch, model.n_node, 6)
    positions = model.X[None]+displacement[:, :, :3]
    cached = provider.force_batch(q, displacement=displacement, positions=positions)
    actual = got.detach().cpu().numpy()
    assert np.linalg.norm(actual-expected)/max(np.linalg.norm(expected), 1.e-30) < 1.e-10
    cached_host = cached.detach().cpu().numpy()
    assert np.linalg.norm(cached_host-actual)/max(np.linalg.norm(actual), 1.e-30) < 1.e-10
    saved = got.clone()
    replacement = provider.force_batch(q*.5)
    assert got.data_ptr() != replacement.data_ptr()
    torch.testing.assert_close(got, saved, rtol=0., atol=0.)
    provider.check_errors()


def test_changed_body_basis_is_rejected(source):
    original = source.model
    changed = replace(original, phi=original.phi.clone())
    changed.phi[0, 0] += max(1., abs(float(changed.phi[0, 0]))*1.e-5)
    with pytest.raises(ValueError, match="phi|basis"):
        source.provider.validate_model(changed)
