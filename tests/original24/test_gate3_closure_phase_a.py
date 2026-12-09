import csv
import json
from pathlib import Path
import pytest
from src.experiments.gate3_closure_phase_a import (horizon_schedule,implementation_signature,audit,run)
ROOT=Path(__file__).resolve().parents[2]

def test_control_12_12_has_no_early_target():
    assert sum(r['prematurely_enforced'] for r in horizon_schedule(12,12))==0

def test_regression_24_12_exposes_twelve_early_targets():
    rows=horizon_schedule(24,12)
    assert len(rows)==24 and sum(r['prematurely_enforced'] for r in rows)==12
    assert rows[0]['optimisation_endpoint_hour']==12
    assert rows[12]['optimisation_endpoint_hour']==24

def test_signature_matches_current_repo():
    assert implementation_signature(ROOT/'src/experiments/gate3gd_reserve.py')

def test_invalid_horizons():
    with pytest.raises(ValueError): horizon_schedule(0,12)
    with pytest.raises(ValueError): horizon_schedule(24,-1)

def test_audit_is_read_only_and_writes_all_outputs(tmp_path):
    if not (ROOT / "G0_Research_Specification.md").exists():
        pytest.skip("Historical Gate 0 research specification is outside the public archive: G0_Research_Specification.md")
    source=ROOT/'src/experiments/gate3gd_reserve.py'
    old=source.read_bytes()
    report=run(ROOT,tmp_path,hours=24,horizon=12)
    assert source.read_bytes()==old
    assert report['premature_constraint_steps_if_existing_policy_used']==12
    assert not report['validated_fuel_savings_claim_admissible']
    assert (tmp_path/'gate3_closure_phase_a_verification.json').is_file()
    with (tmp_path/'evidence_inventory.csv').open() as f:
        assert len(list(csv.DictReader(f)))>=10
    assert len(list(csv.DictReader((tmp_path/'horizon_semantics.csv').open())))==24
    assert json.loads((tmp_path/'gate3_closure_phase_a_verification.json').read_text())['controller_modified'] is False
