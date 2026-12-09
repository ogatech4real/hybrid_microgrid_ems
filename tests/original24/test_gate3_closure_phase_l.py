import pytest
from src.experiments.gate3_closure_phase_l import differences,state_fields,COMPARE
from src.experiments.gate3b_predictive import build_case

def test_exact_state_no_guard():
    d=differences(.5,1.,.5,1.)
    assert d['max_state_error']==0 and not d['mismatch_guard_tripped']
def test_soc_guard():
    assert differences(.5,1.,.5011,1.)['mismatch_guard_tripped']
def test_hydrogen_guard():
    assert differences(.5,1.,.5,1.0011)['mismatch_guard_tripped']
def test_boundary_not_triggered():
    assert not differences(.5,1.,.5005,1.0005)['mismatch_guard_tripped']
def test_comparison_scenarios_and_state():
    assert COMPARE==('nominal','load_plus_5pct','combined_5pct')
    _,s=build_case('P4');f=state_fields(s)
    assert {'soc','h2_kg','el_prev_kw','dg_on'}<=f.keys()
