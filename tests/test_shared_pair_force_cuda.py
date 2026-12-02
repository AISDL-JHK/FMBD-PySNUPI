"""Optional CUDA tests of the conservative analytic assembly pair force."""
import math
import numpy as np
import pytest
import torch

from FMBD.interaction._shared_pair_force import SharedPairForce


PHYSICS = dict(
    capture=dict(temperature=300., rest_distance_nm=.34, depth_kbt=8.,
                 width_nm=1., switch_on_nm=4., cutoff_nm=6.),
    docking=dict(rest_distance_nm=.34, depth_kbt=8., inverse_range_nm=3.,
                 switch_on_nm=1., cutoff_nm=2.),
    interbody_DH=dict(min_distance_nm=.2, force_cutoff_nm=5.030433234545913,
                     kappa_per_nm=.7951601409855651, prefactor_pN_nm2=1.4130848799022298))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('binding', [False, True])
@pytest.mark.parametrize('periodic', [False, True])
def test_force_is_negative_autograd_energy_gradient(binding, periodic):
    pytest.importorskip('cupy')
    distances = [0., 1.e-13, 1.e-12, .1, .2, .34, 1., 1.5, 2., 4., 5., 6., 7.]
    for r in (.2, 1., 2., 4., 6., PHYSICS['interbody_DH']['force_cutoff_nm']):
        distances += [np.nextafter(r, 0.), r, np.nextafter(r, math.inf)]
    x = torch.zeros((len(distances)*2, 3), device='cuda', dtype=torch.float64)
    x[1::2, 0] = torch.as_tensor(distances, device=x.device)
    if periodic:
        x[1::2, 0] += 50.
    x.requires_grad_()
    pairs = torch.arange(len(x), device=x.device).reshape(-1, 2)
    d = x[1::2]-x[::2]
    if periodic:
        d = d-torch.round(d/50.)*50.
    r = torch.linalg.vector_norm(d, dim=1)
    def switch(a, b):
        z = ((r-a)/(b-a)).clamp(0., 1.)
        return (1.-z)**4*(1.+z*(4.+z*(10.+20.*z)))
    if binding:
        energy = -.013806504*300.*torch.log1p(math.expm1(8.)*torch.exp(-.5*(r-.34)**2)*switch(4., 6.))
        e = torch.exp(-3.*(r-.34))
        energy = energy + .013806504*300.*8.*(e**2-2.*e)*switch(1., 2.)
    else:
        dh = PHYSICS['interbody_DH']
        k, pref, rm, rc = (dh[a] for a in ('kappa_per_nm', 'prefactor_pN_nm2', 'min_distance_nm', 'force_cutoff_nm'))
        cap = pref*math.exp(-k*rm)*(k/rm+1./rm**2)
        umin = pref*math.exp(-k*rm)/rm
        low = torch.where(r < 1.e-12, umin+cap*(rm-1.e-12)+.5*cap/1.e-12*(1.e-24-r**2), umin+cap*(rm-r))
        base = pref*torch.exp(-k*r.clamp_min(rm))/r.clamp_min(rm)
        energy = torch.where(r <= rc, torch.where(r < rm, low, base)-pref*math.exp(-k*rc)/rc, 0.)
    expected = -torch.autograd.grad(energy.sum(), x)[0]
    actual = SharedPairForce(PHYSICS)(x.detach(), pairs if binding else pairs[:0],
                                     pairs[:0] if binding else pairs, 50. if periodic else None)
    torch.testing.assert_close(actual, expected, rtol=3.e-12, atol=3.e-10)


def test_invalid_parameters_fail_before_cuda():
    from copy import deepcopy
    for section, key, value in [('capture', 'width_nm', 0.), ('interbody_DH', 'min_distance_nm', 1.e-15),
                                ('docking', 'cutoff_nm', .5), ('capture', 'rest_distance_nm', math.nan)]:
        physics = deepcopy(PHYSICS)
        physics[section][key] = value
        with pytest.raises(ValueError):
            SharedPairForce(physics)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_invalid_indices_and_untracked_inference_lists():
    pytest.importorskip('cupy')
    evaluator = SharedPairForce(PHYSICS)
    x = torch.tensor([[0., 0., 0.], [1., 0., 0.]], device='cuda', dtype=torch.float64)
    empty = torch.empty((0, 2), device=x.device, dtype=torch.int64)
    for row in ([0, 2], [-1, 1]):
        with pytest.raises(ValueError, match='indices'):
            evaluator(x, torch.tensor([row], device=x.device), empty)
    with torch.inference_mode():
        pairs = torch.tensor([[0, 1]], device=x.device)
        a = evaluator(x, pairs, empty)
        pairs[0] = 0
        b = evaluator(x, pairs, empty)
    assert float(a.abs().max()) > 0.
    torch.testing.assert_close(b, torch.zeros_like(x), atol=0., rtol=0.)
