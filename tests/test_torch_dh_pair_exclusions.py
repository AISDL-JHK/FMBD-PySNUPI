from types import SimpleNamespace

import numpy as np
import pytest
import torch

from FMBD.interaction import DebyeHuckelInteraction


def _system(device):
    xa = torch.tensor([[0., 0., 0.], [0., 1., 0.]], dtype=torch.float64, device=device)
    xb = torch.tensor([[.5, 0., 0.], [.5, 1., 0.]], dtype=torch.float64, device=device)
    def body(x):
        return SimpleNamespace(model=SimpleNamespace(n_node=2, X=x),
                               reconstruction=SimpleNamespace(x=x, xrel=x))
    return SimpleNamespace(bodies={'a': body(xa), 'b': body(xb)})


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_exact_pair_exclusion_preserves_other_repulsion(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    system = _system(device)
    context = SimpleNamespace(step=0, environment={'Mg_mM': 20.})
    base = DebyeHuckelInteraction('a', 'b')
    base.initialize(system, context)
    original = base.compute(system, context, diagnostics=True)
    interaction = DebyeHuckelInteraction('a', 'b', excluded_pairs=[[0, 0], [0, 0]])
    interaction.initialize(system, context)
    result = interaction.compute(system, context, diagnostics=True)
    assert set(map(tuple, interaction._pairs.cpu().numpy())) == {(0, 1), (1, 0), (1, 1)}
    assert result.diagnostics['n_used'] == 3
    assert 0 < result.energy < original.energy
    forces = result.nodal_wrenches
    torch.testing.assert_close(forces['a'].force.sum(0) + forces['b'].force.sum(0),
                               torch.zeros(3, dtype=torch.float64, device=device))
    # Excluding (0,0) must remove exactly its analytic pair force, not all
    # interactions involving node 0. The (0,1) off-axis contribution survives.
    eps, _, kappa, charge = interaction._parameters(context)
    pref = charge**2 / (4*np.pi*eps*interaction.relative_permittivity)
    magnitude = pref*np.exp(-kappa*.5)*(kappa/.5 + 1/.5**2)
    expected = original.nodal_wrenches['a'].force.clone()
    expected[0, 0] += magnitude
    torch.testing.assert_close(forces['a'].force, expected)
    assert forces['a'].force[0, 1] < 0
    # Frozen-list reinitialization must also apply a changed exclusion set.
    interaction.freeze_neighbor_list = True
    interaction.excluded_pairs = [[0, 0], [0, 1], [1, 0], [1, 1]]
    interaction.initialize(system, context)
    empty = interaction.compute(system, context, diagnostics=True)
    assert empty.diagnostics['n_used'] == 0
    assert empty.energy.item() == 0
    torch.testing.assert_close(empty.nodal_wrenches['a'].force, torch.zeros_like(expected))


@pytest.mark.parametrize('pairs,error', [
    ([[0]], ValueError), ([[.5, 0]], TypeError),
    ([[True, False]], TypeError), ([[-1, 0]], IndexError),
    ([[0, 2]], IndexError),
])
def test_invalid_pair_exclusions(pairs, error):
    system = _system('cpu')
    with pytest.raises(error):
        DebyeHuckelInteraction('a', 'b', excluded_pairs=pairs).initialize(system, None)
