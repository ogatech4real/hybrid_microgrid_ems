from types import SimpleNamespace
import pytest
from src.experiments import gate3gd_reserve as m

BAND={'hard_terminal_soc_floor':.495,'hard_terminal_soc_ceiling':.505,
      'hard_terminal_h2_floor_kg':1.75,'hard_terminal_h2_ceiling_kg':2.25}

def test_interim_solve_omits_all_terminal_constraints(monkeypatch):
    seen={}
    def fake(*args,**kw): seen.update(kw); return 'ok'
    monkeypatch.setattr(m,'optimize',fake)
    assert m.solve_guarded(None,None,[1.],[2.],BAND,3.,enforce_terminal=False)=='ok'
    assert all(k not in seen for k in BAND)
    assert seen['terminal_soc_target'] is None
    assert seen['terminal_h2_target_kg'] is None

def test_visible_endpoint_enforces_all_four_bounds(monkeypatch):
    seen={}
    monkeypatch.setattr(m,'optimize',lambda *a,**kw: seen.update(kw))
    m.solve_guarded(None,None,[1.],[2.],BAND,3.,enforce_terminal=True)
    assert all(seen[k]==v for k,v in BAND.items())

def test_invalid_enforcement_mode_rejected():
    with pytest.raises(ValueError,match='boolean'):
        m.solve_guarded(None,None,[1],[1],BAND,3,enforce_terminal='false')

def test_interim_solve_failure_not_retried(monkeypatch):
    calls=[]
    def fail(*args,**kw): calls.append(kw); raise RuntimeError('infeasible')
    monkeypatch.setattr(m,'optimize',fail)
    with pytest.raises(RuntimeError,match='infeasible'):
        m.solve_guarded(None,None,[1],[1],BAND,3,enforce_terminal=False)
    assert len(calls)==1

def test_longer_window_uses_correct_policy_and_reports(monkeypatch):
    import numpy as np
    state=SimpleNamespace(battery=SimpleNamespace(soc=.5),h2=SimpleNamespace(m_kg=0.))
    prm=SimpleNamespace(dt_h=1.,battery=SimpleNamespace(soc_min=.2,soc_max=.9,e_kwh=400),hydrogen=SimpleNamespace(tank_kg=100))
    monkeypatch.setattr(m,'build_case',lambda plant:(prm,state))
    monkeypatch.setattr(m,'load_case',lambda **kw:(list(range(100)),np.ones(100),np.ones(100)))
    monkeypatch.setattr(m,'causal_forecast',lambda series,index,n:np.ones(n))
    decisions=[]
    def fake_guard(state,prm,fl,fp,band,time_limit,*,enforce_terminal=True):
        decisions.append(enforce_terminal)
        return SimpleNamespace(status='optimal',hard_terminal_enforced=enforce_terminal,
           action={'p_dg_kw':0.,'p_fc_kw':0.,'p_el_kw':0.},
           planned=[{'predicted_unserved_kw':0.,'planned_soc':.5,'planned_h2_kg':0.}])
    monkeypatch.setattr(m,'solve_guarded',fake_guard)
    def fake_step(state,load,pv,action,prm):
        return state,{'p_unserved_kw':0.,'soc':.5,'h2_kg':0.,'p_dg_kw':0.,'p_fc_kw':0.,
                      'p_el_kw':0.,'p_balance_error_kw':0.,'diesel_fuel_l':0.}
    monkeypatch.setattr(m,'step',fake_step)
    report,rows=m.replay_variant(offset=24,hours=24,horizon=12,soc=.5,h2=0.)
    assert report['status']=='COMPLETE' and len(rows)==24
    assert decisions==[False]*12+[True]*12
    assert report['interim_unconstrained_reserve_steps']==12
    assert report['hard_terminal_enforcement_steps']==12
    assert all(not r['hard_terminal_enforced'] for r in rows[:12])
    assert all(r['hard_terminal_enforced'] for r in rows[12:])
    assert all(r['evaluation_endpoint_step']==48 for r in rows)
