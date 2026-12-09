import numpy as np
from src.experiments.gate4d_uncertainty_excitation import (
    OFFSETS, STRESSES, POLICIES, paired_admissibility, run_case)
from src.experiments.gate3_closure_phase_i import planning_inputs


def test_fixed_comparison_scope():
    assert len(OFFSETS)*len(STRESSES)*len(POLICIES)==36


def test_reference_forecast_causal_and_stress_exogenous():
    baseline=np.array([20.+i for i in range(60)])
    pv=np.zeros(60)
    f0,_=planning_inputs(baseline,pv,30,12,.0001)
    f1,_=planning_inputs(baseline,pv,30,12,.0001)
    assert np.array_equal(f0,f1)
    assert abs(1.05*baseline[30]-f0[0])>.01


def test_incomplete_comparison_rejected():
    try:paired_admissibility([])
    except ValueError:pass
    else:raise AssertionError('Incomplete experiment incorrectly accepted')


def test_actual_and_forecast_channels_explicit():
    assert 'forecast_loads' in run_case.__code__.co_varnames
    assert 'forecast_pvs' in run_case.__code__.co_varnames
