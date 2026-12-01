"""Opt-in geometric/Morse stable-binding policy, independent of CUDA imports.

This is an operational state classifier, not a force law or an equilibrium
claim. A single rolling-window predicate controls acquisition, retention and
permission to leave FMBD after the separate post-docking relaxation hold.
"""
from collections import deque
from copy import deepcopy
import math

import numpy as np


def validate_stable_binding(config, pair_count):
    required = {'sample_interval_ps', 'window_ns', 'minimum_good_fraction',
        'short_distance_nm', 'minimum_short_pairs', 'near_distance_nm',
        'minimum_near_pairs', 'maximum_tilt_deg', 'maximum_abs_roll_deg',
        'morse_energy_upper_kBT', 'reference_frames'}
    if set(config) != required:
        raise ValueError('Unsupported/missing stable_binding policy key')
    for key in ('sample_interval_ps', 'window_ns', 'short_distance_nm', 'near_distance_nm',
                'maximum_tilt_deg', 'maximum_abs_roll_deg'):
        if not math.isfinite(float(config[key])) or float(config[key]) <= 0.:
            raise ValueError(f'stable_binding.{key} must be finite and positive')
    interval, window = float(config['sample_interval_ps']), 1000. * float(config['window_ns'])
    # The accelerated engine commits common 10 ps intervals.
    if interval < 10. or abs(interval / 10. - round(interval / 10.)) > 1.e-10:
        raise ValueError('stable_binding sample interval must be a multiple of 10 ps')
    if window < interval or abs(window / interval - round(window / interval)) > 1.e-10:
        raise ValueError('stable_binding window must be an integer number of samples')
    fraction = float(config['minimum_good_fraction'])
    if not math.isfinite(fraction) or not 0. < fraction <= 1.:
        raise ValueError('stable_binding minimum_good_fraction must be in (0, 1]')
    for key in ('minimum_short_pairs', 'minimum_near_pairs'):
        count = config[key]
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= pair_count:
            raise ValueError(f'stable_binding.{key} exceeds the port pair count')
    if config['short_distance_nm'] >= config['near_distance_nm']:
        raise ValueError('stable_binding short distance must be below near distance')
    if config['minimum_short_pairs'] > config['minimum_near_pairs']:
        raise ValueError('stable_binding short count must not exceed near count')
    if max(config['maximum_tilt_deg'], config['maximum_abs_roll_deg']) > 180.:
        raise ValueError('stable_binding angular bounds must not exceed 180 degrees')
    if not math.isfinite(float(config['morse_energy_upper_kBT'])) or config['morse_energy_upper_kBT'] >= 0.:
        raise ValueError('stable_binding requires a negative finite Morse energy bound')
    frames = config['reference_frames']
    if set(frames) != {'L', 'R'}:
        raise ValueError('stable_binding reference_frames must contain L and R')
    for frame in frames.values():
        matrix = np.asarray(frame, dtype=float)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.allclose(matrix.T @ matrix, np.eye(3), rtol=0., atol=1.e-8)
                or np.linalg.det(matrix) <= 0.):
            raise ValueError('stable_binding frames must be proper orthonormal matrices')


class StableBindingWindow:
    """Time-covered windows; duplicate timestamps and MC gaps cannot add dwell."""
    tolerance_ps = 1.e-3  # Also covers FP64 clock rounding near 100 ms.

    def __init__(self, config):
        self.config = deepcopy(config)
        self.interval = float(config['sample_interval_ps'])
        self.window = 1000. * float(config['window_ns'])
        self.fraction = float(config['minimum_good_fraction'])
        self.rows = {}

    def due(self, key, time_ps):
        rows = self.rows.get(key)
        return not rows or float(time_ps) - rows[-1][0] >= self.interval - self.tolerance_ps

    def update(self, key, time_ps, good):
        t = float(time_ps)
        if not math.isfinite(t):
            raise ValueError('Stable-binding timestamp must be finite')
        rows = self.rows.setdefault(key, deque())
        if rows:
            delta = t - rows[-1][0]
            if delta < -self.tolerance_ps:
                raise ValueError('Stable-binding clock moved backwards')
            if delta < self.interval - self.tolerance_ps:
                return self.qualifies(key, t)
            if delta > self.interval + self.tolerance_ps:
                rows.clear()  # Unobserved MC/restart gaps are NOT stable dwell.
        rows.append((t, bool(good)))
        while rows and rows[0][0] < t - self.window - self.tolerance_ps:
            rows.popleft()
        return self.qualifies(key, t)

    def qualifies(self, key, time_ps):
        if not self.covered(key, time_ps):
            return False
        rows = self.rows.get(key)
        return sum(good for _, good in rows) >= self.fraction * len(rows) - 1.e-10

    def covered(self, key, time_ps):
        rows = self.rows.get(key)
        if not rows:
            return False
        t = float(time_ps)
        return (abs(t - rows[-1][0]) <= self.tolerance_ps
            and rows[-1][0] - rows[0][0] >= self.window - self.tolerance_ps)

    def forget(self, key):
        self.rows.pop(key, None)

    def state_dict(self):
        return dict(config=deepcopy(self.config), rows={k: list(v) for k, v in self.rows.items()})

    def load_state_dict(self, state):
        if state['config'] != self.config:
            raise ValueError('Stable-binding checkpoint policy differs')
        restored = {}
        for key, records in state['rows'].items():
            rows = deque()
            for t, good in records:
                if (not math.isfinite(t) or (rows and
                        abs(t - rows[-1][0] - self.interval) > self.tolerance_ps)):
                    raise ValueError('Invalid stable-binding checkpoint history')
                rows.append((float(t), bool(good)))
            if rows and rows[-1][0] - rows[0][0] > self.window + self.tolerance_ps:
                raise ValueError('Stable-binding checkpoint exceeds its rolling window')
            restored[str(key)] = rows
        self.rows = restored


def fitted_frame(reference, current, material_frame):
    a, b = reference - reference.mean(0), current - current.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    correction = np.diag([1., 1., np.linalg.det(vt.T @ u.T)])
    return vt.T @ correction @ u.T @ material_frame


def morse_energy_kbt(distances, parameters):
    r = np.asarray(distances)
    exponential = np.exp(-np.asarray(parameters['inverse_range_nm']) * (r - parameters['rest_distance_nm']))
    z = np.clip((r - parameters['switch_on_nm']) /
                (parameters['cutoff_nm'] - parameters['switch_on_nm']), 0., 1.)
    switch = (1. - z)**4 * (1. + z * (4. + z * (10. + 20. * z)))
    return float(np.sum(np.asarray(parameters['depth_kbt']) * (exponential**2 - 2. * exponential) * switch))


class StableBindingController:
    """Adapter for accelerated worlds, without modifying force/MC physics."""
    def __init__(self, world, config):
        validate_stable_binding(config, world.port_size)
        self.world, self.config = world, deepcopy(config)
        self.history = StableBindingWindow(config)
        self.reference = self._host(world.model.X)
        self.indices = dict(L=world.left, R=world.right)
        self.frames = {k: np.asarray(v) for k, v in config['reference_frames'].items()}

    @staticmethod
    def _host(value):
        if isinstance(value, np.ndarray):
            return value
        if hasattr(value, 'detach'):
            return value.detach().cpu().numpy()
        return value.get()

    @staticmethod
    def key(edge):
        return ':'.join(map(str, edge))

    def observe(self, edge, distances):
        w, p = self.world, self.config
        distances = np.asarray(distances, dtype=np.float64)
        if distances.shape != (w.port_size,) or not np.isfinite(distances).all():
            raise FloatingPointError('Invalid stable-binding pair distances')
        short, near = int((distances <= p['short_distance_nm']).sum()), int((distances < p['near_distance_nm']).sum())
        details = dict(short_pairs=short, near_pairs=near)
        if short < p['minimum_short_pairs'] or near < p['minimum_near_pairs']:
            return False, details
        i, a, j, b = edge
        frame = []
        for body, side in ((i, a), (j, b)):
            ids = self.indices[side]
            frame.append(fitted_frame(self.reference[ids], self._host(w.xyz[body, ids]), self.frames[side]))
        relative = frame[0].T @ frame[1]
        tilt = float(np.degrees(np.arccos(np.clip(relative[2, 2], -1., 1.))))
        roll = float(np.degrees(np.arctan2(relative[1, 0], relative[0, 0])))
        dock = w.parameters['binding']['docking']
        port = 0 if a == 'R' else 1
        parameters = {k: np.asarray(dock[k])[port*w.port_size:(port+1)*w.port_size]
                      for k in ('rest_distance_nm', 'depth_kbt', 'inverse_range_nm')}
        parameters.update({k: dock[k] for k in ('switch_on_nm', 'cutoff_nm')})
        energy = morse_energy_kbt(distances, parameters)
        details.update(tilt_deg=tilt, roll_deg=roll, morse_energy_kBT=energy)
        good = (tilt <= p['maximum_tilt_deg'] and abs(roll) <= p['maximum_abs_roll_deg']
                and energy <= p['morse_energy_upper_kBT'])
        return bool(good), details

    def detect(self):
        w, samples = self.world, {}
        active = sorted(w.active)
        # Always retain occupied bonds in the observation set.
        edges = {edge for edge in w.bonds if edge[0] in w.active and edge[2] in w.active}
        for index, i in enumerate(active):
            for j in active[index+1:]:
                edges.update((i, a, j, b) for _, a, b in w.eligible_ports(i, j))
        distances_by_pair = {}
        for edge in sorted(edges):
            key = self.key(edge)
            if not self.history.due(key, w.t_ps):
                continue
            i, a, j, b = edge
            if (i, j) not in distances_by_pair:
                distances_by_pair[i, j] = self._host(w.energy.distances(i, j))
            port = 0 if a == 'R' else 1
            d = distances_by_pair[i, j][port*w.port_size:(port+1)*w.port_size]
            good, details = self.observe(edge, d)
            # Do not allocate unbounded all-false histories for distant pairs.
            if not good and key not in self.history.rows and edge not in w.bonds:
                continue
            qualified = self.history.update(key, w.t_ps, good)
            samples[edge] = qualified, details
        for edge, (qualified, details) in samples.items():
            if edge not in w.bonds or qualified or not self.history.covered(self.key(edge), w.t_ps):
                continue
            i, a, j, b = edge
            w.bonds.remove(edge)
            w.occupied.difference_update(((i, a), (j, b)))
            key = self.key(edge)
            w.full_since.pop(key, None)
            w.release_since.pop(key, None)
            if w.post_dock_relaxation.pop(key, None) is not None:
                w.event('post_dock_relaxation_cancelled', bond=list(edge), reason='stable_binding_window_failed')
            self.history.forget(key)
            w.event('bond_released', bond=list(edge), reason='stable_binding_window_failed', **details)
            w.merge_bond_clusters()
            w.membership = None
        for edge, (qualified, details) in samples.items():
            i, a, j, b = edge
            if (not qualified or edge in w.bonds or (i, a) in w.occupied or (j, b) in w.occupied):
                continue
            w.bonds.add(edge)
            w.occupied.update(((i, a), (j, b)))
            w.merge_bond_clusters()
            duration = float(w.cfg['post_dock_relax_ns']) * 1000.
            key = self.key(edge)
            if duration:
                w.post_dock_relaxation[key] = dict(bond=list(edge), started_ps=w.t_ps, until_ps=w.t_ps+duration)
            w.event('docked', bond=list(edge), policy='stable_binding_window', **details)
            if duration:
                w.event('post_dock_relaxation_started', bond=list(edge), duration_ns=duration/1000.,
                        until_time_us=(w.t_ps+duration)/1.e6)
            w.membership = None

    def ready_to_freeze(self, members):
        w, selected = self.world, set(members)
        if w.relaxation_pending(members):
            return False
        return all(self.history.qualifies(self.key(edge), w.t_ps) for edge in w.bonds
                   if edge[0] in selected and edge[2] in selected)
