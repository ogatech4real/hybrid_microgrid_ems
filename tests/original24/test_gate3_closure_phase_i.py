import pytest
import numpy as np
from src.experiments.gate3_closure_phase_i import planning_inputs,audit

def test_zero_margin_matches_causal_nowcast():
    x=np.arange(70,dtype=float)+1
    a,b=planning_inputs(x,x,30,3,0)
    assert list(a)==list(b)
    assert a[0]==31

def test_positive_margin_explicit():
    x=np.arange(70,dtype=float)+1
    a,b=planning_inputs(x,x,30,3,.001)
    assert np.allclose(a-b,.001)

def test_negative_margin_rejected():
    with pytest.raises(ValueError):planning_inputs(np.ones(40),np.ones(40),25,2,-1)

def test_invalid_window_count(tmp_path):
    with pytest.raises(ValueError):audit(offsets=[2496],out=tmp_path)

def test_no_zero_candidate_margin(tmp_path):
    with pytest.raises(ValueError):audit(margin_kw=0,out=tmp_path)
