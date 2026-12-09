import math
from pathlib import Path
import pytest
from src.experiments.gate3c_comparison import terminal_metrics, compare, load_case
from src.experiments.gate3b_predictive import build_case
from src.sim.microgrid_simulator import step


def test_complete_aligned_real_input():
    i,d,p=load_case(profile='flat')
    assert len(d)==len(p)==len(i)==8760
    assert d.min()>=0 and p.min()>=0


def test_provenance_rejects_bad_inputs():
    with pytest.raises(ValueError):load_case(profile='not_real')
    with pytest.raises(ValueError):load_case(loss_fraction=1.)


def test_terminal_inventory_units():
    prm,st=build_case('P4')
    n,led=step(st,70.,0.,{'u_dg':1,'p_dg_kw':70.},prm)
    t=terminal_metrics(st,n,prm,soc_tol=.01,h2_tol_kg=1.)
    assert t['terminal_match']
    assert math.isclose(t['battery_delta_kwh'],0.)


def test_terminal_depleted_not_fuel_comparable():
    prm,st=build_case('P4')
    nxt,led=step(st,100.,0.,{'p_bat_dis_kw':80.},prm)
    t=terminal_metrics(st,nxt,prm,soc_tol=.01)
    assert not t['terminal_match']
    assert t['battery_shortfall_kwh']>0


def test_short_3_controller_replay(tmp_path):
    r=compare(steps=2,horizon=3,out=tmp_path)
    assert len(r['results'])==3
    assert (tmp_path/'dispatch_all.csv').exists()
    assert (tmp_path/'controller_summary.csv').exists()
    assert all(x['max_balance_residual_kw']<1e-6 for x in r['results'])
    assert all(x['steps']==2 for x in r['results'])
    assert r['strict_fuel_comparison_admissible']==(r['all_terminal_states_matched_to_initial'] and r['similar_reliability_tolerance_kwh'] and all(x['fallback_count']==0 for x in r['results']))


def test_invalid_comparison_controls(tmp_path):
    with pytest.raises(ValueError):compare(steps=0,out=tmp_path)
    with pytest.raises(ValueError):compare(controllers=('unknown',),out=tmp_path)
