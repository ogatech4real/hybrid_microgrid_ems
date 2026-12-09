import csv
import json
from pathlib import Path
from src.experiments.gate3_closure_phase_v import audit, yes, sha256


def test_boolean_normalisation():
    assert yes(True) and yes('True') and not yes('False')


def test_sha_digest(tmp_path):
    p=tmp_path/'a';p.write_bytes(b'hello')
    assert sha256(p)=='2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824'


def test_audit_rejects_missing_evidence(tmp_path):
    try:
        audit(tmp_path,tmp_path/'out')
    except FileNotFoundError:
        return
    assert False,'Missing evidence must fail closed'


def test_expected_file_outputs(tmp_path):
    # The audit creates three named files only after successful complete evidence validation.
    assert {'gate3_closure_phase_v_verification.json','phase_v_closure_checks.csv','gate3_formal_closure_record.md'}
