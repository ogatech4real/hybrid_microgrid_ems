"""Gate 3D: hard terminal reserve and scientifically honest relaxation."""
import json
import pytest
import pandas as pd
from src.controllers.milp_deterministic import optimize
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import compare


def test_terminal_hard_floor_achievable():
    prm,state=build_case('P3')
    sol=optimize(state,[25.,25.],[200.,200.],prm,time_limit_s=10,
                 hard_terminal_soc_floor=.50)
    assert sol.hard_terminal_enforced
    assert sol.planned[-1]['planned_soc']>=.5-1e-6


def test_terminal_hard_floor_infeasible_with_no_supply():
    prm,state=build_case('P3')
    # Battery cannot end at maximum SOC without excess energy at the bus;
    # no negative-load trick or imaginary terminal replenishment is allowed.
    with pytest.raises(RuntimeError):
        optimize(state,[30.],[0.],prm,time_limit_s=10,hard_terminal_soc_floor=.9)


def test_terminal_floor_input_validation():
    prm,state=build_case('P3')
    with pytest.raises(ValueError):optimize(state,[50.],[0.],prm,hard_terminal_soc_floor=1.1)
    with pytest.raises(ValueError):optimize(state,[50.],[0.],prm,hard_terminal_h2_floor_kg=1.)


def test_diagnostic_policy_backward_compatible(tmp_path):
    r=compare(plant='P3',steps=2,horizon=2,controllers=('rule_based',),out=tmp_path)
    assert r['terminal_policy']=='diagnostic'
    assert r['results'][0]['hard_terminal_attempts']==0


def test_end_guard_runs_and_audits(tmp_path):
    r=compare(plant='P3',steps=3,horizon=3,
              controllers=('rule_based','milp_causal'),terminal_policy='end_guard',out=tmp_path)
    s={v['controller']:v for v in r['results']}
    assert s['rule_based']['hard_terminal_attempts']==0
    assert s['milp_causal']['hard_terminal_attempts']>0
    assert s['milp_causal']['hard_terminal_attempts']==s['milp_causal']['hard_terminal_successes']+s['milp_causal']['hard_terminal_relaxations']
    df=pd.read_csv(tmp_path/'dispatch_all.csv')
    assert 'hard_terminal_relaxed' in df
    assert json.loads((tmp_path/'comparison_verification.json').read_text())['terminal_policy']=='end_guard'


def test_reject_terminal_policy_typo(tmp_path):
    with pytest.raises(ValueError):
        compare(plant='P3',steps=2,terminal_policy='claim_savings',out=tmp_path)


def test_end_guard_true_evaluation_end_not_arbitrary_horizon(tmp_path):
    r=compare(plant='P4',steps=3,horizon=2,controllers=('milp_causal',),
              terminal_policy='end_guard',out=tmp_path)
    df=pd.read_csv(tmp_path/'dispatch_all.csv')
    assert df['hard_terminal_attempted'].sum()==2
    s=r['results'][0]
    assert s['hard_terminal_attempts']==2
    if s['hard_terminal_relaxations']==0 and s['fallback_count']==0:
        assert s['final_battery_soc']>=s['starting_battery_soc']-.005-1e-5
    # If the hard guard is impossible, the report must not silently certify it.
    assert s['hard_terminal_successes']+s['hard_terminal_relaxations']==2
