import csv
from pathlib import Path
import pytest
from src.experiments.gate3_closure_phase_u import as_bool,matrix_key,compare_case,read_frozen_cases,verify_matrix

def test_bool_evidence():
    assert as_bool('True') and not as_bool('False')
    with pytest.raises(ValueError):as_bool('maybe')

def test_keys_are_type_stable():
    assert matrix_key('nominal','1200','2.0')==('nominal',1200,2.)

def test_case_comparison_rejects_reserve_mismatch():
    base=dict(status='COMPLETE',completed_steps=24,hours=24,joint_reserve_met=True,strict_pass=True,
        engineering_unserved_kwh=0,el_clipping_kwh=0,terminal_soc=.495,terminal_h2_kg=0)
    frozen={k:str(v) for k,v in base.items()}
    assert compare_case(base,frozen)[0]
    base['joint_reserve_met']=False
    assert 'joint_reserve_met' in compare_case(base,frozen)[1]

def test_case_comparison_rejects_electrolyser_clip():
    base=dict(status='COMPLETE',completed_steps=24,hours=24,joint_reserve_met=True,strict_pass=True,
        engineering_unserved_kwh=0,el_clipping_kwh=0,terminal_soc=.495,terminal_h2_kg=0)
    frozen={k:str(v) for k,v in base.items()}
    base['el_clipping_kwh']=.001
    assert not compare_case(base,frozen)[0]

def test_frozen_evidence_exact_matrix_required(tmp_path):
    path=tmp_path/'certified_cases.csv'
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['policy','stress','offset','target_h2_kg']);w.writeheader()
        w.writerow(dict(policy='shadow_fc_el_certified',stress='nominal',offset=1200,target_h2_kg=0))
    with pytest.raises(ValueError,match='exact 32-case'):read_frozen_cases(tmp_path)

def test_integrity_detects_wrong_trace_continuity():
    rows=[dict(stress='nominal',offset=1200,target_h2_kg=0,completed_steps=1,
        engineering_unserved_kwh=0,el_clipping_kwh=0)]*32
    with pytest.raises(ValueError):verify_matrix(rows,[])
