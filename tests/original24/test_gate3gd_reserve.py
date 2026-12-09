from types import SimpleNamespace
import pytest
from src.experiments.gate3gd_reserve import solve_guarded, replay_variant


def test_guarded_passes_both_inventory_bands(monkeypatch):
    import src.experiments.gate3gd_reserve as m
    seen={}
    def fake(*args,**kw): seen.update(kw); return 'ok'
    monkeypatch.setattr(m,'optimize',fake)
    band={'hard_terminal_soc_floor':.495,'hard_terminal_soc_ceiling':.505,
          'hard_terminal_h2_floor_kg':1.75,'hard_terminal_h2_ceiling_kg':2.25}
    assert solve_guarded(None,None,[10],[5],band,3)=='ok'
    assert all(seen[k]==v for k,v in band.items())
    assert seen['terminal_soc_target'] is None and seen['terminal_h2_target_kg'] is None


def test_guarded_rejects_mismatched_horizon():
    with pytest.raises(ValueError):solve_guarded(None,None,[1,2],[3],{},2)


def test_invalid_configuration():
    with pytest.raises(ValueError):replay_variant(hours=0)
    with pytest.raises(ValueError):replay_variant(plant='P3')


def test_guarded_does_not_retry_on_failure(monkeypatch):
    import src.experiments.gate3gd_reserve as m
    calls=[]
    def fail(*a,**kw): calls.append(kw);raise RuntimeError('infeasible')
    monkeypatch.setattr(m,'optimize',fail)
    with pytest.raises(RuntimeError,match='infeasible'):
        solve_guarded(None,None,[1],[1],{'hard_terminal_soc_floor':.5},2)
    assert len(calls)==1


def test_replay_reports_infeasibility_without_fallback(monkeypatch):
    import numpy as np
    import src.experiments.gate3gd_reserve as m
    prm=SimpleNamespace(battery=SimpleNamespace(soc_min=.2,soc_max=.9,e_kwh=400),hydrogen=SimpleNamespace(tank_kg=100))
    state=SimpleNamespace(battery=SimpleNamespace(soc=.5),h2=SimpleNamespace(m_kg=0.))
    monkeypatch.setattr(m,'build_case',lambda plant:(prm,state))
    monkeypatch.setattr(m,'load_case',lambda **kw:(list(range(60)),np.ones(60),np.ones(60)))
    monkeypatch.setattr(m,'solve_guarded',lambda *a: (_ for _ in ()).throw(RuntimeError('infeasible')))
    report,rows=m.replay_variant(offset=24,hours=2,horizon=2)
    assert report['status']=='STOPPED_UNCERTIFIED'
    assert report['failure']['classification']=='SOLVER_INFEASIBLE'
    assert report['completed_steps']==0 and report['fallback_count']==0
    assert rows==[] and not report['joint_target_met']
