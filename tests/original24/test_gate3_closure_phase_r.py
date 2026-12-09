import pytest
from src.experiments.gate3_closure_phase_r import certify_el_off_action,audit,MAX_OFF_EL_RESIDUAL_KW

def test_off_positive_residual_zeroed():
    action={'u_el':0,'p_el_kw':3.227883056e-6}
    assert certify_el_off_action(action)==pytest.approx(3.227883056e-6)
    assert action['p_el_kw']==0.

def test_on_power_preserved():
    a={'u_el':1,'p_el_kw':10.0};assert certify_el_off_action(a)==0.;assert a['p_el_kw']==10.

def test_off_zero_preserved():
    a={'u_el':0,'p_el_kw':0.};assert certify_el_off_action(a)==0.;assert a['p_el_kw']==0.

def test_off_large_rejected_without_mutation():
    a={'u_el':0,'p_el_kw':MAX_OFF_EL_RESIDUAL_KW*2}
    with pytest.raises(ArithmeticError):certify_el_off_action(a)
    assert a['p_el_kw']==MAX_OFF_EL_RESIDUAL_KW*2

def test_negative_off_rejected():
    a={'u_el':0,'p_el_kw':-1e-8}
    with pytest.raises(ArithmeticError):certify_el_off_action(a)

def test_frozen_margin_enforced(tmp_path):
    with pytest.raises(ValueError):audit(margin_kw=.001,out=tmp_path)
