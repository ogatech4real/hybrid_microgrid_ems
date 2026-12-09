import pytest
from src.experiments.gate3c_comparison import reliability_metrics,pairwise_terminal_admissibility,compare
from src.experiments.gate3c_seasonal import WINDOW_OFFSETS,run

def test_roundoff_shortfalls_not_real_outages():
    r=reliability_metrics([0.,1e-5,2e-5],1.,event_threshold_kw=.001)
    assert r['raw_unserved_kwh']>0
    assert r['engineering_unserved_kwh']==0
    assert r['engineering_loss_event_count']==0

def test_actual_outage_detected():
    r=reliability_metrics([0.,.5,.002],1.)
    assert r['engineering_loss_event_count']==2
    assert r['engineering_unserved_kwh']>.5

def test_loss_threshold_boundary_and_bad_inputs():
    assert reliability_metrics([.001],1.)['engineering_loss_event_count']==0
    with pytest.raises(ValueError):reliability_metrics([-2],1.)
    with pytest.raises(ValueError):reliability_metrics([0],1.,event_threshold_kw=-1)

def test_strict_pairwise_rejects_unmatched():
    def entry(name,match):
        return dict(controller=name,plant='P4',profile='evening_peak',loss_fraction=.05,
            terminal_match=match,engineering_unserved_kwh=0.,fallback_count=0,
            fuel_l_generic_NOT_VALIDATED=10.)
    p=pairwise_terminal_admissibility([entry('a',False),entry('b',True)])
    assert len(p)==1 and p[0]['strict_fuel_comparison_admissible'] is False

def test_strict_pairwise_matches_when_real_inventories_match():
    def entry(name):
        return dict(controller=name,plant='P4',profile='flat',loss_fraction=.05,
            terminal_match=True,engineering_unserved_kwh=0.,fallback_count=0,
            fuel_l_generic_NOT_VALIDATED=10.)
    assert pairwise_terminal_admissibility([entry('a'),entry('b')])[0]['strict_fuel_comparison_admissible']

def test_comparison_reports_tolerant_lolp_and_pairwise(tmp_path):
    r=compare(steps=2,horizon=3,out=tmp_path,controllers=('rule_based','milp_causal'))
    assert (tmp_path/'pairwise_admissibility.csv').exists()
    assert len(r['pairwise_terminal_admissibility'])==1
    for x in r['results']:
        assert x['engineering_unserved_kwh']<=x['raw_unserved_kwh']+1e-8

def test_windows_are_predeclared():
    assert len(WINDOW_OFFSETS)==5
    assert min(WINDOW_OFFSETS.values())>=24
    assert len(set(WINDOW_OFFSETS.values()))==5

def test_seasonal_short_smoke(tmp_path):
    r=run(hours=1,horizon=2,profiles=('flat',),controllers=('rule_based',),out=tmp_path)
    assert r['runs']==5
    assert (tmp_path/'seasonal_controller_summary.csv').exists()
