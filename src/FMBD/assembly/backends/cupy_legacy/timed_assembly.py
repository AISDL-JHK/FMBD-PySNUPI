"""Run the assembly driver with lightweight inclusive wall timers.

No CUDA synchronization is added. Timings include synchronization already
present in each method; GPU attribution must be checked with a short profile.
"""
from functools import wraps
from time import perf_counter
import sys
from .assembly import Assembly as BaseAssembly, atomic_json, now


class Assembly(BaseAssembly):
    """Compatibility engine with instance-local timing storage."""
    pass


METHODS = (
    'route', 'advance_singleton_search', 'advance_far', 'advance_mc', 'advance_mc_packet',
    'advance_fmbd', 'build_fmbd', 'detect_docking', 'snapshot', 'save_checkpoint',
)


def save_timings(world, final=False):
    atomic_json(world.out/'performance_timings.json', dict(
        updated_at=now(), final=final,
        wall_elapsed_s=perf_counter()-world.started,
        time_us=world.t_ps/1.e6, n_units=world.n,
        note='Inclusive host wall durations; no added CUDA synchronization. '
             'Nested methods overlap and must not be summed blindly.',
        methods=getattr(world, '_wall_timings', {}),
        mc_batch_stats=(world._batched_mc.counters if hasattr(world, '_batched_mc') else {}),
        resident_mc_stats=(world._resident_cluster.counters if hasattr(world, '_resident_cluster') else {}),
        fpt_screen_stats=(world._fpt_screen.counters if hasattr(world, '_fpt_screen') else {}),
        dcd_publication=(world._dcd_publisher.status if hasattr(world,'_dcd_publisher') else {}),
    ))



def _safe_save_timings(world, final=False):
    # Diagnostics must never replace a physics/checkpoint error or turn a
    # completed state into a silent failure. Preserve a visible diagnostic.
    try:
        save_timings(world, final=final)
    except Exception as exc:
        world._timing_write_error = repr(exc)
        try:
            print(f'FMBD assembly performance timings could not be saved: {exc!r}', file=sys.stderr)
        except Exception:
            pass

def instrument(name):
    original = getattr(Assembly, name)

    @wraps(original)
    def measured(self, *args, **kwargs):
        begin = perf_counter()
        try:
            return original(self, *args, **kwargs)
        finally:
            elapsed = perf_counter()-begin
            if not hasattr(self, '_wall_timings'):
                self._wall_timings = {}
            row = self._wall_timings.setdefault(name, dict(calls=0, wall_s=0., max_s=0.))
            row['calls'] += 1
            row['wall_s'] += elapsed
            row['max_s'] = max(row['max_s'], elapsed)
            if name == 'save_checkpoint':
                _safe_save_timings(self)
    setattr(Assembly, name, measured)


for method in METHODS:
    instrument(method)

original_run = Assembly.run


@wraps(original_run)
def timed_run(self, **kwargs):
    try:
        return original_run(self, **kwargs)
    finally:
        _safe_save_timings(self, final=True)


Assembly.run = timed_run
