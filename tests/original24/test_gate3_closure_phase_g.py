import pytest
from src.experiments.gate3_closure_phase_g import variant_state,classify
from src.experiments.gate3b_predictive import build_case

def test_counterfactual_is_copy():
    _,s=build_case('P4');old=s.h2.m_kg
    t=variant_state(s,h2_kg=2,el_prev_kw=0)
    assert t.h2.m_kg==2 and s.h2.m_kg==old and t is not s

def test_counterfactual_preserves_unedited_commitment():
    _,s=build_case('P4');t=variant_state(s,h2_kg=1,el_prev_kw=10)
    assert t.dg.u_on==s.dg.u_on and t.el.u_on==s.el.u_on

def test_classify_infeasibility():
    assert classify(RuntimeError('Model Infeasible'))=='SOLVER_INFEASIBLE'

def test_classify_timeout_not_infeasible():
    assert classify(RuntimeError('Time limit'))=='NOT_CERTIFIED'

def test_invalid_state_rejected_by_controller():
    from src.controllers.milp_deterministic import optimize
    prm,s=build_case('P4');t=variant_state(s,h2_kg=-1,el_prev_kw=0)
    with pytest.raises(ValueError):optimize(t,[50],[20],prm)
