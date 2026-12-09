from types import SimpleNamespace
from unittest.mock import patch
import pytest
from src.experiments.gate4h_executable_electrolyser import (first_hour_el_off, electrolyser_rejected_on_forecast, make_optimizer)
from src.controllers import milp_deterministic as milp


def test_first_hour_off_row_is_added_once():
    model=milp._LP()
    model.var('ue[0]',binary=True)
    with patch.object(milp._LP,'solve', lambda self,obj,time: len(self.rows)):
        with first_hour_el_off():
            assert model.solve([],1)==1
            assert model.solve([],1)==1
    terms,lo,hi=model.rows[0]
    assert (terms,lo,hi)==({0:1.0},0.0,0.0)


def test_no_guard_when_electrolyser_off():
    solution=SimpleNamespace(action={'u_el':0})
    assert not electrolyser_rejected_on_forecast(solution,None,[10],[0],None)


def test_rejection_detected_from_unchanged_plant():
    solution=SimpleNamespace(action={'u_el':1})
    prm=SimpleNamespace(electrolyzer=SimpleNamespace(p_kw_min=10.))
    with patch('src.experiments.gate4h_executable_electrolyser.step',return_value=(None,{'p_el_kw':0.})):
        assert electrolyser_rejected_on_forecast(solution,None,[20],[5],prm)


def test_optimizer_does_not_reoptimize_when_executable():
    solution=SimpleNamespace(status='optimal',action={'u_el':0})
    with patch.object(milp,'optimize',return_value=solution) as solve:
        counters={}; ans=make_optimizer(None,[1],[0],None,counters)('x')
    assert ans is solution and solve.call_count==1 and counters=={}


def test_optimizer_requires_successful_off_reoptimization():
    first=SimpleNamespace(status='optimal',action={'u_el':1})
    second=SimpleNamespace(status='optimal',action={'u_el':0})
    with patch.object(milp,'optimize',side_effect=[first,second]) as solve, patch(
            'src.experiments.gate4h_executable_electrolyser.electrolyser_rejected_on_forecast',return_value=True):
        counters={}; ans=make_optimizer(None,[1],[0],None,counters)('x')
    assert ans is second and solve.call_count==2 and counters['el_reoptimizations']==1
