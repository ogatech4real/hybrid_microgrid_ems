import pytest
from src.experiments.gate3_closure_phase_h import ALPHAS,interpolate,bus_deficit
from src.experiments.gate3b_predictive import build_case

def test_interpolation_endpoints():
    assert interpolate(2,4,0)==2 and interpolate(2,4,1)==4

def test_interpolation_midpoint():
    assert interpolate(2,4,.5)==3

def test_interpolation_rejects_outside():
    with pytest.raises(ValueError):interpolate(0,1,1.01)

def test_alpha_monotone():
    assert ALPHAS[0]==0 and ALPHAS[-1]==1 and all(a<b for a,b in zip(ALPHAS,ALPHAS[1:]))

def test_bus_deficit_simple():
    prm,_=build_case('P4')
    action={'p_el_kw':0,'u_el':0,'p_bat_dis_kw':10,'p_fc_kw':0,'p_dg_kw':0,'p_bat_ch_kw':0}
    assert bus_deficit(action,50,30,prm)==10
