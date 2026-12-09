from types import SimpleNamespace
import pytest
from src.experiments.gate3_closure_phase_e import action,differences,inspect_plan,run

def test_action_keys():
    a={'p_bat_ch_kw':1,'p_bat_dis_kw':0,'p_el_kw':0,'p_fc_kw':0,'p_dg_kw':0,'u_el':0,'u_fc':0,'u_dg':0,'extra':12}
    assert 'extra' not in action(a)

def test_difference_sign():
    a={'p_bat_ch_kw':2,'p_bat_dis_kw':0,'p_el_kw':0,'p_fc_kw':0,'p_dg_kw':0,'u_el':0,'u_fc':0,'u_dg':0}
    b=dict(a,p_bat_ch_kw=1)
    assert differences(a,b)['p_bat_ch_kw']==1

def test_invalid_penultimate():
    with pytest.raises(ValueError,match='penultimate'):
        run(decision_step=2517)

def test_invalid_duration():
    with pytest.raises(ValueError):run(hours=1)

def test_two_step_required():
    with pytest.raises(ValueError,match='exactly two'):
        inspect_plan(None,SimpleNamespace(planned=[{}]),[],[],None,{},1,'x')
