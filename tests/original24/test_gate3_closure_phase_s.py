import pytest
from src.experiments.gate3_closure_phase_s import flag, num, key, audit

def test_boolean_valid():
    assert flag('True') and not flag('False')

def test_boolean_bad():
    with pytest.raises(ValueError):flag('true')

def test_numeric_nan_rejected():
    with pytest.raises(ValueError):num('nan')

def test_key_reconstructs():
    assert key(dict(stress='nominal',target_h2_kg='2.0',offset='1200',policy='unchanged'))==('nominal',2.,1200,'unchanged')

def test_missing_evidence_fails(tmp_path):
    with pytest.raises(FileNotFoundError):audit(source=tmp_path,out=tmp_path/'output')
