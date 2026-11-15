"""Declarative assembly inputs. Framework times are ps; run endpoints are us."""
from dataclasses import dataclass
import math


def _positive(value, name, *, zero=False):
    if not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")


@dataclass(frozen=True)
class AssemblyOptions:
    box_nm: float = 2500.0
    dt_mc_ps: float = 10.0
    dt_fmbd_ps: float = 5.0
    temperature_K: float = 300.0
    handoff_nm: float = 3.0
    guard_nm: float = 8.5
    post_dock_relaxation_ns: float = 200.0
    seed: int = 0
    snapshot_interval_us: float = 1.0
    checkpoint_interval_s: float = 30.0
    dcd_publish_min_interval_s: float = 60.0
    dcd_copy_budget_fraction: float = 0.05

    def __post_init__(self):
        for name in ('box_nm', 'dt_mc_ps', 'dt_fmbd_ps', 'temperature_K',
                     'handoff_nm', 'guard_nm', 'snapshot_interval_us', 'checkpoint_interval_s',
                     'dcd_publish_min_interval_s'):
            _positive(getattr(self, name), name)
        _positive(self.post_dock_relaxation_ns, 'post_dock_relaxation_ns', zero=True)
        if not math.isfinite(self.dcd_copy_budget_fraction) or not 0. < self.dcd_copy_budget_fraction < 1.:
            raise ValueError('dcd_copy_budget_fraction must be between zero and one')
        ratio = self.dt_mc_ps / self.dt_fmbd_ps
        if ratio < 1 or abs(ratio - round(ratio)) > 1.e-10:
            raise ValueError('dt_mc_ps must be an integer multiple of dt_fmbd_ps')
        if self.guard_nm < self.handoff_nm:
            raise ValueError('guard_nm must be >= handoff_nm')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')

    @property
    def kBT(self):
        return 0.013806504 * self.temperature_K  # pN nm


@dataclass(frozen=True)
class BindingSite:
    name: str
    body: str
    nodes: tuple[int, ...]
    kind: str

    def __post_init__(self):
        object.__setattr__(self, 'nodes', tuple(self.nodes))
        if not self.name or not self.body or not self.kind or not self.nodes:
            raise ValueError('binding site requires name, body, kind and nodes')
        if any(type(i) is not int or i < 0 for i in self.nodes) or len(set(self.nodes)) != len(self.nodes):
            raise ValueError('binding site nodes must be distinct nonnegative integers')


@dataclass(frozen=True)
class DockingRule:
    kind_a: str
    kind_b: str
    docked_nm: float | tuple[float, ...] = 1.5
    capture_nm: float = 3.0
    dwell_ns: float = 10.0
    release_nm: float = 8.0
    release_dwell_ns: float = 10.0
    energy_name: str | None = None
    energy_upper_pn_nm: float | None = None

    def __post_init__(self):
        if not self.kind_a or not self.kind_b:
            raise ValueError('docking rule needs two site kinds')
        values = self.docked_nm if isinstance(self.docked_nm, (tuple, list)) else (self.docked_nm,)
        if not values:
            raise ValueError('docked_nm must not be empty')
        for value in values:
            _positive(value, 'docked_nm')
        if isinstance(self.docked_nm, (tuple, list)):
            object.__setattr__(self, 'docked_nm', tuple(values))
        for name in ('capture_nm', 'release_nm'):
            _positive(getattr(self, name), name)
        for name in ('dwell_ns', 'release_dwell_ns'):
            _positive(getattr(self, name), name, zero=True)
        if max(values) > self.capture_nm or self.release_nm <= max(values):
            raise ValueError('require docked_nm <= capture_nm and release_nm > docked_nm')
        if (self.energy_name is None) != (self.energy_upper_pn_nm is None):
            raise ValueError('provide both energy_name and energy_upper_pn_nm')
        if self.energy_upper_pn_nm is not None and not math.isfinite(self.energy_upper_pn_nm):
            raise ValueError('energy bound must be finite')
