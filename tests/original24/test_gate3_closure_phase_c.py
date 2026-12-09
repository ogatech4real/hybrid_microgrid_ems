import pandas as pd
import pytest
from src.experiments.gate3_closure_phase_c import checkpoints_from_trace, classify_reachability, reconstruct
from src.experiments.gate3b_predictive import build_case

def test_checkpoint_selection_samples_observed_only():
    df=pd.DataFrame({'step_index':range(100,123)})
    assert checkpoints_from_trace(df,100,24)==[100,112,118,122,123]

def test_checkpoint_filter_requested():
    df=pd.DataFrame({'step_index':range(100,103)})
    assert checkpoints_from_trace(df,100,24,[0,1,4,23])==[100,101]

def test_oracle_verdicts_distinct():
    assert classify_reachability([{'status':'OPTIMAL_ZERO_SHED'},{'status':'SOLVER_INFEASIBLE'}]).startswith('LOSS_')
    assert classify_reachability([{'status':'SOLVER_INFEASIBLE'}]).startswith('INITIAL_')
    assert classify_reachability([{'status':'OPTIMAL_ZERO_SHED'}]).startswith('CERTIFIED_')

def test_reconstruct_rejects_gap():
    prm,st=build_case('P4')
    with pytest.raises(ValueError,match='Missing or duplicated'):
        reconstruct(pd.DataFrame([{'step_index':101}]),prm,st,[0]*200,[0]*200,100)

def test_reconstruct_requires_requested_action():
    prm,st=build_case('P4')
    with pytest.raises(KeyError):
        reconstruct(pd.DataFrame([{'step_index':100}]),prm,st,[0]*200,[0]*200,100)
