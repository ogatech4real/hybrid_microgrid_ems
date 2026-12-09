import pytest
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3_closure_phase_m import diagnose_row, audit

def record(m,req=5.,on=1):
    return {'stress':'load_plus_5pct','target_h2_kg':0.,'step_index':5205,
       'prior_h2_kg':m,'prior_fc_prev_kw':0.,'prior_fc_on':0,
       'action_p_fc_kw':req,'action_u_fc':on,'ledger_p_fc_kw':0.,'ledger_u_fc':0,
       'planned_h2_kg':0.,'executed_h2_kg':m,'h2_error_kg':m,
       'ledger_p_unserved_kw':5.,'mismatch_guard_tripped':True}

def test_recorded_threshold_shuts_down():
    prm,_=build_case('P4');r=diagnose_row(record(.27275453159025576),prm)
    assert r['simulator_branch']=='HYDROGEN_CAP_BELOW_MINIMUM'
    assert 0<r['h2_shortfall_to_min_kg']<1e-7 and r['recomputed_fc_kw']==0

def test_at_minimum_inventory_accepts_request():
    prm,_=build_case('P4');needed=5*prm.dt_h/(prm.fuelcell.eta*prm.hydrogen.lhv_kwh_per_kg)
    r=record(needed);r['ledger_p_fc_kw']=5.;r['ledger_u_fc']=1
    out=diagnose_row(r,prm);assert out['recomputed_fc_on']==1
    assert out['branch_matches_ledger']

def test_uncommitted_stays_off():
    prm,_=build_case('P4');r=diagnose_row(record(1.,req=0.,on=0),prm)
    assert r['simulator_branch']=='CONVERTER_ENFORCE_OFF'

def test_reject_incomplete_record(tmp_path):
    (tmp_path/'transition_audit.csv').write_text('stress,step_index\nload_plus_5pct,5205\n')
    with pytest.raises(ValueError,match='Missing Phase L'):audit(tmp_path,tmp_path/'out')

def test_reject_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):audit(tmp_path,tmp_path/'out')
