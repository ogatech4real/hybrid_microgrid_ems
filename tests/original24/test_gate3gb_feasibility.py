import pytest
from src.experiments.gate3gb_feasibility import classify,validate_targets,assess
from src.experiments.gate3b_predictive import build_case

def test_classify():
    assert classify('model is Infeasible')=='SOLVER_INFEASIBLE'
    assert classify('Time limit reached')=='NOT_CERTIFIED_TIME_LIMIT'
    assert classify('other error')=='NOT_CERTIFIED_OTHER'

def test_invalid_joint_target():
    prm,_=build_case('P4')
    with pytest.raises(ValueError,match='outside physical bounds'):
        validate_targets(-1,0,prm,.005,.25)
    with pytest.raises(ValueError,match='outside physical bounds'):
        validate_targets(.5,prm.hydrogen.tank_kg+1,prm,.005,.25)
    with pytest.raises(ValueError,match='slack'):
        validate_targets(.5,0,prm,-.1,.25)

def test_joint_target_is_bounded():
    prm,_=build_case('P4')
    x=validate_targets(prm.battery.soc_min,0,prm,.005,.25)
    assert x['hard_terminal_soc_floor']==prm.battery.soc_min
    assert x['hard_terminal_h2_floor_kg']==0

def test_failure_does_not_get_marked_feasible(monkeypatch):
    import src.experiments.gate3gb_feasibility as m
    prm,state=build_case('P4')
    def fail(*args,**kwargs):raise RuntimeError('Primary reliability MILP not certified optimal: model is infeasible')
    monkeypatch.setattr(m,'optimize',fail)
    row=assess(state,prm,[1],[0],.5,0)
    assert row['status']=='SOLVER_INFEASIBLE'
    assert not row['solver_certified'] and not row['zero_shed_certified']

def test_optimal_with_shedding_is_not_zero_shed(monkeypatch):
    import src.experiments.gate3gb_feasibility as m
    from types import SimpleNamespace
    prm,state=build_case('P4')
    monkeypatch.setattr(m,'optimize',lambda *a,**kw:SimpleNamespace(primary_unserved_kwh=2,planned=[{'planned_soc':.5,'planned_h2_kg':0}],primary_message='Optimal'))
    row=assess(state,prm,[1],[0],.5,0)
    assert row['solver_certified'] and not row['zero_shed_certified']
    assert row['status']=='OPTIMAL_WITH_SHEDDING'
