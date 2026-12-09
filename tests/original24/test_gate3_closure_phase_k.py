import numpy as np
import pytest
from src.experiments.gate3_closure_phase_k import (SELECTED_MARGIN_KW,STRESSES,
    validate,stress_trajectories,sha)

def test_fixed_margin():
    validate((1000,2000),(0.,2.),24,12,SELECTED_MARGIN_KW)
    with pytest.raises(ValueError):validate((1000,2000),(0.,2.),24,12,.001)

def test_validation_rejects_duplicate_offsets():
    with pytest.raises(ValueError):validate((1000,1000),(0.,2.),24,12,SELECTED_MARGIN_KW)

def test_trajectory_stresses_are_distinct_and_nonnegative():
    a,b=stress_trajectories([10,20],[5,0],1.05,.95)
    assert np.allclose(a,[10.5,21]) and np.allclose(b,[4.75,0])

def test_stress_matrix_is_fixed():
    assert len(STRESSES)==4 and STRESSES['nominal']==(1.,1.)

def test_negative_pv_is_rejected():
    with pytest.raises(ValueError):stress_trajectories([1],[-1],1,1)
