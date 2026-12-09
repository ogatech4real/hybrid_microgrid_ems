import pytest
from src.experiments.gate3_closure_phase_j import validate_matrix, assessed_success,DEFAULT_OFFSETS,DEFAULT_MARGINS,DEFAULT_TARGETS

def test_prespecified_matrix_valid():
    validate_matrix(DEFAULT_OFFSETS,DEFAULT_MARGINS,DEFAULT_TARGETS,24,12)

def test_distinct_offsets_required():
    with pytest.raises(ValueError):validate_matrix([1000,1000,2496],DEFAULT_MARGINS,DEFAULT_TARGETS,24,12)

def test_margin_order_required():
    with pytest.raises(ValueError):validate_matrix(DEFAULT_OFFSETS,[0,.01,.001],DEFAULT_TARGETS,24,12)

def test_multiple_targets_required():
    with pytest.raises(ValueError):validate_matrix(DEFAULT_OFFSETS,DEFAULT_MARGINS,[2.],24,12)

def test_strict_criterion_rejects_small_nonzero_shedding():
    r=dict(status='COMPLETE',completed_steps=24,hours=24,joint_reserve_met=True,engineering_unserved_kwh=5e-5,el_clipping_kwh=0)
    assert not assessed_success(r)
    r['engineering_unserved_kwh']=0
    assert assessed_success(r)
