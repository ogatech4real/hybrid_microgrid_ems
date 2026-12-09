from types import SimpleNamespace
from unittest.mock import patch
import pytest
from src.controllers.gate3_executable_dispatch import optimize_executable,DispatchCertificationError

def sample(power,ue=0,fc=0,uf=0):
    prm=SimpleNamespace(fuelcell=SimpleNamespace(eta=.55,p_kw_min=5),hydrogen=SimpleNamespace(lhv_kwh_per_kg=33.33),dt_h=1.)
    state=SimpleNamespace(h2=SimpleNamespace(m_kg=0.))
    sol=SimpleNamespace(status='optimal',action=dict(u_el=ue,p_el_kw=power,u_fc=uf,p_fc_kw=fc))
    return state,prm,sol

def check(power,ue=0,fc=0,uf=0):
    state,prm,sol=sample(power,ue,fc,uf)
    with patch('src.controllers.gate3_executable_dispatch.shadow_fc_min_guard') as guard:
        guard.return_value.__enter__.return_value=True
        with patch('src.controllers.gate3_executable_dispatch.milp.optimize',return_value=sol):
            return optimize_executable(state,[10.],[0.],prm)

def test_bounded_off_residual_exactly_zero():
    result,cert=check(3.2278830564363833e-6)
    assert result.action['p_el_kw']==0 and cert.cleaned_el_off_kw>0

def test_above_bound_rejected():
    with pytest.raises(DispatchCertificationError):check(1.1e-5)

def test_on_power_unchanged():
    result,cert=check(10.,ue=1)
    assert result.action['p_el_kw']==10. and cert.cleaned_el_off_kw==0

def test_off_zero_unchanged():
    result,cert=check(0.)
    assert result.action['p_el_kw']==0 and cert.cleaned_el_off_kw==0

def test_nonoptimal_rejected():
    state,prm,sol=sample(0.)
    sol.status='infeasible'
    with patch('src.controllers.gate3_executable_dispatch.shadow_fc_min_guard') as guard:
        with patch('src.controllers.gate3_executable_dispatch.milp.optimize',return_value=sol):
            with pytest.raises(DispatchCertificationError):optimize_executable(state,[10.],[0.],prm)

def test_invalid_fc_rejected():
    with pytest.raises(DispatchCertificationError):check(0.,fc=5.,uf=1)
