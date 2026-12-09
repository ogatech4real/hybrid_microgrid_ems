import json
import numpy as np
import pytest
from src.experiments.gate3b_predictive import causal_forecast,conservative_fallback,build_case,replay
from src.controllers.milp_deterministic import optimize
from src.sim.microgrid_simulator import step


def test_causal_no_future_leakage():
    data=np.arange(200,dtype=float)+5
    baseline=causal_forecast(data,100,12)
    altered=data.copy();altered[101:]=99999
    assert np.array_equal(baseline,causal_forecast(altered,100,12))


def test_forecast_exact_nowcast_and_past_day():
    data=np.arange(100,dtype=float)
    f=causal_forecast(data,50,5)
    assert f.tolist()==[50,27,28,29,30]


def test_forecast_validation():
    with pytest.raises(ValueError):causal_forecast(np.ones(20),20,5)
    with pytest.raises(ValueError):causal_forecast(np.ones(20),5,0)


def test_terminal_soft_target_protects_reliability():
    prm,state=build_case('P4')
    sol=optimize(state,[140,140,140],[0,0,0],prm,terminal_soc_target=.9)
    assert sol.status=='optimal'
    assert sol.terminal_soc_shortfall_kwh>=0
    _,ledger=step(state,140,0,sol.action,prm)
    assert abs(ledger['soc']-sol.planned[0]['planned_soc'])<1e-5


def test_terminal_target_bad_rejected():
    prm,state=build_case('P2')
    with pytest.raises(ValueError):optimize(state,[40],[0],prm,terminal_soc_target=1.1)


def test_fallback_dispatch_physical():
    prm,state=build_case('P4')
    action=conservative_fallback(state,130,0,prm)
    _,ledger=step(state,130,0,action,prm)
    assert abs(ledger['p_balance_error_kw'])<1e-6


def test_short_causal_replay(tmp_path):
    result=replay(steps=3,horizon=4,out=tmp_path)
    assert result['steps']==3 and result['fallback_count']==0
    assert result['max_first_step_discrepancy']<1e-3
    assert result['mean_absolute_lead1_load_error_kw']>=0
    assert (tmp_path/'dispatch_replay.csv').exists()


def test_injected_solver_failure_uses_fallback(tmp_path):
    result=replay(steps=2,horizon=3,out=tmp_path,force_failure_step=1)
    assert result['fallback_count']==1
    assert result['max_balance_residual_kw']<1e-6
    rows=(tmp_path/'dispatch_replay.csv').read_text()
    assert 'Injected solver failure' in rows
