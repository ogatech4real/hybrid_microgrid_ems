import numpy as np
import pytest
from src.experiments.gate3_closure_phase_f import violations,suffix_vector,capture_solvers
from src.controllers.milp_deterministic import _LP

def test_constraint_row_gap():
    m={'names':('a[0]',),'lb':np.array([0.]),'ub':np.array([3.]),'integer':np.array([0]),'rows':[({0:2.},4.,8.)]}
    assert violations(m,np.array([1.]),'x')[0]['violation']==2

def test_bound_gap():
    m={'names':('a[0]',),'lb':np.array([0.]),'ub':np.array([3.]),'integer':np.array([0]),'rows':[]}
    assert violations(m,np.array([4.]),'x')[0]['violation']==1

def test_integer_gap():
    m={'names':('a[0]',),'lb':np.array([0.]),'ub':np.array([1.]),'integer':np.array([1]),'rows':[]}
    assert violations(m,np.array([.2]),'x')[-1]['violation']==pytest.approx(.2)

def test_suffix_renaming():
    two={'names':('a[0]','a[1]'),'x':np.array([2.,3.])}
    one={'names':('a[0]',)}
    assert suffix_vector(two,one).tolist()==[3.]

def test_solve_capture_restores():
    original=_LP.solve
    with capture_solvers() as records:
        m=_LP();j=m.var('a',lo=0,hi=2);res=m.solve(np.array([1.]),2)
        assert records and records[0]['status']==0
    assert _LP.solve is original
