"""Gate 3E tests for joint terminal bands and truthful retrospective accounting."""
import pytest
from src.experiments.gate3b_predictive import build_case
from src.controllers.milp_deterministic import optimize
from src.experiments.gate3e_accounting import joint_inventory, diagnose_relaxation
from src.experiments.gate3c_comparison import compare
from src.experiments.gate3e_audit import audit


def test_joint_accounting_zero():
    p,s=build_case('P4');r=joint_inventory(s,s,p)
    assert r['joint_terminal_matched'] and r['hydrogen_delta_chemical_lhv_kwh']==0

def test_joint_accounting_rejects_invalid_tolerances():
    p,s=build_case('P4')
    with pytest.raises(ValueError):joint_inventory(s,s,p,soc_tolerance=-1)

def test_inverted_soc_band_rejected():
    p,s=build_case('P3')
    with pytest.raises(ValueError):optimize(s,[20.],[100.],p,hard_terminal_soc_floor=.6,hard_terminal_soc_ceiling=.5)

def test_inverted_h2_band_rejected():
    p,s=build_case('P4')
    with pytest.raises(ValueError):optimize(s,[20.],[100.],p,hard_terminal_h2_floor_kg=3.,hard_terminal_h2_ceiling_kg=2.)

def test_soc_band_enforced():
    p,s=build_case('P3');r=optimize(s,[20.,20.],[200.,200.],p,
         hard_terminal_soc_floor=.49,hard_terminal_soc_ceiling=.51)
    assert .49-1e-6<=r.planned[-1]['planned_soc']<=.51+1e-6

def test_joint_band_outputs(tmp_path):
    r=compare(plant='P3',steps=3,horizon=3,controllers=('milp_causal',),terminal_policy='joint_band',out=tmp_path)
    s=r['results'][0]
    assert s['hard_terminal_attempts']==s['hard_terminal_successes']+s['hard_terminal_relaxations']
    assert 'joint_hydrogen_delta_max_fc_electric_kwh' in s
    assert (tmp_path/'dispatch_all.csv').exists()
    a=audit(tmp_path)
    assert a['rows']==1

def test_classification_not_physical_proof():
    assert 'cannot_prove' in diagnose_relaxation(True,False)
    assert 'forecast' in diagnose_relaxation(True,True)
    assert diagnose_relaxation(False,None)=='hard_target_solved'

def test_h2_chemical_conversion():
    from dataclasses import replace
    p,s=build_case('P4');end=replace(s,h2=replace(s.h2,m_kg=2.0))
    r=joint_inventory(s,end,p,h2_tolerance_kg=.1)
    assert r['hydrogen_delta_chemical_lhv_kwh']==pytest.approx(2*p.hydrogen.lhv_kwh_per_kg)
    assert not r['joint_terminal_matched']
