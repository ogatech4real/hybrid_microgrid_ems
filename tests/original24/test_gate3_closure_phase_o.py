import pytest
from src.controllers import milp_deterministic as ctrl
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3_closure_phase_o import available_fc_kw, shadow_fc_min_guard, audit


def test_shadow_guard_applies_when_tank_below_minimum():
    prm,state=build_case('P4')
    state.h2.m_kg=0.
    c={'rows_added':0}
    lp=ctrl._LP();lp.var('uf[0]',binary=True)
    with shadow_fc_min_guard(state,prm,c) as below:
        assert below
        # Keep test cheap: inspect patch through a dummy call to original solve on trivial LP.
        import numpy as np
        result=lp.solve(np.zeros(1),1.)
        assert result.status==0
        assert lp.rows[-1][0]=={0:1.}
        assert c['rows_added']==1
    assert c['rows_added']==1


def test_shadow_guard_does_not_modify_replete_tank():
    prm,state=build_case('P4')
    state.h2.m_kg=prm.hydrogen.tank_kg
    c={'rows_added':0}
    with shadow_fc_min_guard(state,prm,c) as below:
        assert not below
    assert c['rows_added']==0


def test_guard_restores_solver_after_scope():
    prm,state=build_case('P4');state.h2.m_kg=0.
    original=ctrl._LP.solve
    with shadow_fc_min_guard(state,prm,{'rows_added':0}):
        assert ctrl._LP.solve is not original
    assert ctrl._LP.solve is original


def test_minimum_capacity_physics():
    prm,state=build_case('P4')
    state.h2.m_kg=0.
    assert available_fc_kw(state,prm)==0.
    state.h2.m_kg=prm.hydrogen.tank_kg
    assert available_fc_kw(state,prm)>prm.fuelcell.p_kw_min


def test_invalid_margin_rejected(tmp_path):
    with pytest.raises(ValueError):
        audit(margin_kw=.001,out=tmp_path)
