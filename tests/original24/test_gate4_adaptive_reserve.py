from types import SimpleNamespace
from unittest.mock import patch
import pytest
from src.controllers.gate4_adaptive_reserve import CausalReserveHistory, optimize_adaptive_executable


def test_no_history_or_insufficient_history_zero():
    h=CausalReserveHistory()
    for i in range(5):
        h.observe_completed_hour(predicted_net_load_kw=40,actual_load_kw=50,actual_pv_kw=0)
    assert h.reserve_kg==0


def test_saturation_and_causal_history_window():
    h=CausalReserveHistory()
    for _ in range(6):
        h.observe_completed_hour(predicted_net_load_kw=40,actual_load_kw=50,actual_pv_kw=0)
    assert h.reserve_kg==2
    for _ in range(24):
        h.observe_completed_hour(predicted_net_load_kw=50,actual_load_kw=50,actual_pv_kw=0)
    assert h.count==24 and h.reserve_kg==0


def test_invalid_observation_rejected():
    with pytest.raises(ValueError):
        CausalReserveHistory().observe_completed_hour(predicted_net_load_kw=float('nan'),actual_load_kw=1,actual_pv_kw=0)


def setup(reserve=True):
    h=CausalReserveHistory()
    if reserve:
        for _ in range(6):
            h.observe_completed_hour(predicted_net_load_kw=40,actual_load_kw=50,actual_pv_kw=0)
    return h,SimpleNamespace(hydrogen=SimpleNamespace(tank_kg=100))


def solution(shed):
    return SimpleNamespace(planned=[{'predicted_unserved_kw':shed}])


def test_only_emergency_when_improves_shedding():
    h,prm=setup()
    requests=[]
    def stub(*args,**kw):
        requests.append(kw['hard_terminal_h2_floor_kg'])
        return solution(3 if kw['hard_terminal_h2_floor_kg']==2 else 0),object()
    with patch('src.controllers.gate4_adaptive_reserve.optimize_executable',side_effect=stub):
        _,_,d=optimize_adaptive_executable(None,[5],[0],prm,history=h)
    assert requests==[2,0] and d.emergency_released and d.predicted_shed_selected_kw==0


def test_no_release_when_no_shed():
    h,prm=setup()
    with patch('src.controllers.gate4_adaptive_reserve.optimize_executable',return_value=(solution(0),object())) as f:
        _,_,d=optimize_adaptive_executable(None,[5],[0],prm,history=h)
    assert f.call_count==1 and not d.emergency_checked


def test_safety_floor_never_released():
    h,prm=setup()
    requests=[]
    def stub(*args,**kw):
        requests.append(kw['hard_terminal_h2_floor_kg'])
        return solution(3 if len(requests)==1 else 0),object()
    with patch('src.controllers.gate4_adaptive_reserve.optimize_executable',side_effect=stub):
        _,_,d=optimize_adaptive_executable(None,[5],[0],prm,history=h,safety_h2_floor_kg=1)
    assert requests==[2,1] and d.enforced_h2_floor_kg==1


def test_cannot_override_other_hydrogen_requirement():
    h,prm=setup()
    with pytest.raises(ValueError):
        optimize_adaptive_executable(None,[5],[0],prm,history=h,hard_terminal_h2_floor_kg=0)
