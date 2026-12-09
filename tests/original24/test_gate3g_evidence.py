import json
import pandas as pd
import pytest
from src.experiments.gate3g_evidence import audit

def fixture_source(path, *, second_b=200., second_h=0., second_loss=0.):
    path.mkdir(parents=True)
    rows=[]
    runs=[]
    for ctrl,b,h,loss in [('rule_based',200.,0.,0.),('milp_causal',second_b,second_h,second_loss)]:
        runs.append({'controller':ctrl,'joint_final_battery_kwh':b,'joint_final_hydrogen_kg':h,
                     'engineering_unserved_kwh':loss,'fuel_l_generic_NOT_VALIDATED':2.,'fallback_count':0})
        for t in (24,25):
            rows.append({'controller':ctrl,'step_index':t,'fallback':False,'hard_terminal_relaxed':False,
                         'p_balance_error_kw':0.,'p_unserved_kw':0.,'diesel_fuel_l':1.})
    pd.DataFrame(rows).to_csv(path/'continuous_dispatch.csv',index=False)
    (path/'continuous_verification.json').write_text(json.dumps({'hours':2,'offset':24,
        'no_storage_resets_between_chunks':True,'terminal_policy':'diagnostic (no artificial chunk end target)','runs':runs}))

def test_matching_inventory_is_screened_not_validated(tmp_path):
    fixture_source(tmp_path/'in')
    r=audit(tmp_path/'in',tmp_path/'out')
    assert r['all_pairwise_generic_comparisons_pass']
    assert not r['validated_savings_admissible']

def test_mismatch_fails_closed(tmp_path):
    fixture_source(tmp_path/'in',second_b=160.,second_h=2.)
    r=audit(tmp_path/'in',tmp_path/'out')
    assert not r['all_pairwise_generic_comparisons_pass']
    assert not r['pairs'][0]['joint_terminal_matched']

def test_unserved_mismatch_fails(tmp_path):
    fixture_source(tmp_path/'in',second_loss=2.)
    assert not audit(tmp_path/'in',tmp_path/'out')['all_pairwise_generic_comparisons_pass']

def test_noncontiguous_fails(tmp_path):
    fixture_source(tmp_path/'in')
    p=tmp_path/'in'/'continuous_dispatch.csv'; d=pd.read_csv(p)
    d.loc[(d.controller=='milp_causal')&(d.step_index==25),'step_index']=27
    d.to_csv(p,index=False)
    assert not audit(tmp_path/'in',tmp_path/'out')['all_pairwise_generic_comparisons_pass']

def test_invalid_tolerance_rejected(tmp_path):
    fixture_source(tmp_path/'in')
    with pytest.raises(ValueError): audit(tmp_path/'in',tmp_path/'out',battery_tol_kwh=-1.)
