"""Operational docking/retention/200 ns hold share one restartable predicate."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from FMBD.assembly.stable_binding import (
    StableBindingController, StableBindingWindow, validate_stable_binding)


def policy(window_ns=.02):
    return dict(sample_interval_ps=10., window_ns=window_ns, minimum_good_fraction=.9,
        short_distance_nm=1., minimum_short_pairs=12, near_distance_nm=2.,
        minimum_near_pairs=20, maximum_tilt_deg=5., maximum_abs_roll_deg=5.,
        morse_energy_upper_kBT=-70., reference_frames={k: np.eye(3).tolist() for k in ('L', 'R')})


def world():
    xy = np.array([(i % 6, i // 6) for i in range(24)]) * 2.5
    x = np.vstack((np.c_[xy, np.zeros(24)], np.c_[xy, np.full(24, 10.)]))
    w = SimpleNamespace(port_size=24, model=SimpleNamespace(X=x),
        left=np.arange(24), right=np.arange(24, 48), active={0, 1}, t_ps=0.,
        xyz=np.stack((x, x + [0., 0., 10.34])),
        bonds=set(), occupied=set(), full_since={}, release_since={}, post_dock_relaxation={},
        cfg=dict(post_dock_relax_ns=.05), membership=None, events=[])
    w.parameters = dict(binding=dict(docking=dict(rest_distance_nm=[.34] * 48,
        depth_kbt=[8.] * 48, inverse_range_nm=[3.] * 48, switch_on_nm=1., cutoff_nm=2.)))
    def distances(i, j):
        return np.r_[np.linalg.norm(w.xyz[j, w.left] - w.xyz[i, w.right], axis=1),
                     np.linalg.norm(w.xyz[j, w.right] - w.xyz[i, w.left], axis=1)]
    w.energy = SimpleNamespace(distances=distances)
    w.eligible_ports = lambda i, j: ((p, a, b) for p, (a, b) in enumerate((('R', 'L'), ('L', 'R')))
        if (i, a) not in w.occupied and (j, b) not in w.occupied)
    w.event = lambda event, **details: w.events.append(dict(event=event, **details))
    w.merge_bond_clusters = lambda: None
    w.relaxation_pending = lambda members: any(w.t_ps < row['until_ps'] - 1.e-6
        for row in w.post_dock_relaxation.values())
    return w


@pytest.mark.parametrize('update', [dict(minimum_short_pairs=25), dict(minimum_good_fraction=1.1),
    dict(sample_interval_ps=5.), dict(window_ns=.025), dict(morse_energy_upper_kBT=0.),
    dict(minimum_near_pairs=2), dict(near_distance_nm=.5)])
def test_invalid_policy_rejected(update):
    p = dict(policy(), **update)
    with pytest.raises(ValueError):
        validate_stable_binding(p, 24)


def test_window_does_not_count_duplicates_or_unobserved_mc_gap():
    h = StableBindingWindow(policy())
    assert not h.update('ab', 0., True)
    assert not h.update('ab', 0., True)
    assert len(h.rows['ab']) == 1
    assert not h.update('ab', 10., True)
    assert h.update('ab', 20., True)
    assert not h.qualifies('ab', 30.)  # No observation at the new geometry/time.
    assert not h.update('ab', 100., True)
    assert len(h.rows['ab']) == 1
    with pytest.raises(ValueError, match='backwards'):
        h.update('ab', 90., True)


def test_90_percent_window_accepts_a_short_excursion_but_not_a_persistent_failure():
    h = StableBindingWindow(policy(.1))
    for t in range(0, 101, 10):
        h.update('ab', t, t != 50)
    assert h.qualifies('ab', 100.)
    h.update('ab', 110., False)
    assert not h.qualifies('ab', 110.)


def test_shared_policy_can_dock_and_finish_hold_with_one_pair_above_old_bound():
    w = world()
    w.xyz[1, 23, 2] += 1.1
    assert not (w.energy.distances(0, 1)[:24] <= .6).all()
    c = StableBindingController(w, policy())
    for t in range(0, 21, 10):
        w.t_ps = t
        c.detect()
    assert w.bonds == {(0, 'R', 1, 'L')}
    assert next(iter(w.post_dock_relaxation.values()))['until_ps'] == 70.
    assert not c.ready_to_freeze((0, 1))
    for t in range(30, 71, 10):
        w.t_ps = t
        c.detect()
    assert c.ready_to_freeze((0, 1))
    assert sum(e['event'] == 'docked' for e in w.events) == 1


def test_lost_stable_binding_cancels_relaxation_and_releases_occupied_ports():
    w = world()
    c = StableBindingController(w, policy())
    for t in range(0, 21, 10):
        w.t_ps = t
        c.detect()
    assert w.bonds
    w.xyz[1] += [0., 0., 20.]
    w.t_ps = 30.
    c.detect()
    assert not w.bonds and not w.occupied and not w.post_dock_relaxation
    assert any(e['event'] == 'post_dock_relaxation_cancelled' for e in w.events)


def test_restart_preserves_windows_and_cold_mc_reactivation_does_not_release_a_bond():
    w = world()
    c = StableBindingController(w, policy())
    for t in range(0, 21, 10):
        w.t_ps = t
        c.detect()
    checkpoint = deepcopy(c.history.state_dict())
    restored = StableBindingWindow(policy())
    restored.load_state_dict(checkpoint)
    assert restored.qualifies('0:R:1:L', 20.)
    assert restored.state_dict() == checkpoint
    w.t_ps = 2000.
    c.detect()
    assert w.bonds  # Cold observation coverage is not evidence of dissociation.
    assert not c.ready_to_freeze((0, 1))
    w.t_ps = 2010.
    c.detect()
    w.t_ps = 2020.
    c.detect()
    assert c.ready_to_freeze((0, 1))


def test_changed_policy_or_corrupt_history_cannot_resume():
    h = StableBindingWindow(policy())
    h.update('ab', 0., True)
    state = h.state_dict()
    state['config']['minimum_good_fraction'] = .8
    with pytest.raises(ValueError, match='differs'):
        h.load_state_dict(state)
    state = h.state_dict()
    state['rows']['ab'].append((15., True))
    with pytest.raises(ValueError, match='history'):
        h.load_state_dict(state)


def test_morse_threshold_rejects_weak_attraction_without_changing_forces():
    w = world()
    w.parameters['binding']['docking']['depth_kbt'] = [.01] * 48
    c = StableBindingController(w, policy())
    for t in range(0, 31, 10):
        w.t_ps = t
        c.detect()
    assert not w.bonds
