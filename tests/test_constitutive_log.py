"""Energy availability must stay visible in the default lifecycle log."""

from types import SimpleNamespace

import pytest
import torch

from FMBD.observer import SimulationLogWriter


def logged_line(tmp_path, energies, *, bodies=('a', 'b')):
    path = tmp_path / 'simulation.log'
    writer = SimulationLogWriter(path, every=1)
    simulation = SimpleNamespace(system=SimpleNamespace(bodies=dict.fromkeys(bodies)),
                                 last_completed_step=1)
    context = SimpleNamespace(step=0, dt=5., time=0.)
    result = SimpleNamespace(context=context, energies=energies, integrator_diagnostics={})
    writer.on_start(simulation, context)
    writer.on_step(simulation, result)
    writer.on_finish(simulation)
    return next(line for line in path.read_text().splitlines() if line.startswith('step='))


def test_complete_linear_energy_retains_existing_numeric_field(tmp_path):
    line = logged_line(tmp_path, {'body.a.strain': torch.tensor(2.),
                                  'body.b.strain': 3., 'binding': -1.})
    assert 'energy_pN_nm=4.000000e+00 ' in line
    assert 'energy_complete=true ' in line
    assert 'reported_energy_pN_nm=4.000000e+00 ' in line
    assert 'missing_internal_energy=- ' in line
    assert 'invalid_energy_terms=- ' in line


def test_missing_nonlinear_energy_does_not_log_partial_sum_as_total(tmp_path):
    line = logged_line(tmp_path, {'body.a.strain': 2., 'binding': -5.})
    assert 'energy_pN_nm=nan ' in line
    assert 'energy_complete=false ' in line
    assert 'reported_energy_pN_nm=-3.000000e+00 ' in line
    assert 'missing_internal_energy=b ' in line


def test_all_internal_energy_unavailable_does_not_become_zero_total(tmp_path):
    line = logged_line(tmp_path, {})
    assert 'energy_pN_nm=nan ' in line
    assert 'energy_complete=false ' in line
    assert 'reported_energy_pN_nm=0.000000e+00 ' in line
    assert 'missing_internal_energy=a,b ' in line


@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), None, torch.ones(2)])
def test_invalid_supplied_energy_marks_incomplete_and_is_excluded_from_reported_sum(tmp_path, invalid):
    line = logged_line(tmp_path, {'body.a.strain': invalid, 'body.b.strain': 3.})
    assert 'energy_pN_nm=nan ' in line
    assert 'energy_complete=false ' in line
    assert 'reported_energy_pN_nm=3.000000e+00 ' in line
    assert 'missing_internal_energy=a ' in line
    assert 'invalid_energy_terms=body.a.strain ' in line
