import numpy as np
import pytest
from types import SimpleNamespace
from src.experiments.gate3_closure_phase_q import extract_el_rows, audit, CASES

def example_lp():
    return SimpleNamespace(names=['el[0]','ue[0]','other[0]'],rows=[
        ({0:1,1:-80},-np.inf,0),({0:1,1:-8},0,np.inf),({0:1,2:1},0,4)])

def test_extracts_two_commitment_rows():
    rows=extract_el_rows(example_lp(),SimpleNamespace(x=[3e-6,0,1],status=0,message='ok'),scenario='s',policy='p',target_step=1221,stage='secondary')
    assert {x['row_name'] for x in rows}=={'el_max_commitment','el_min_commitment'}
    assert next(x for x in rows if x['row_name']=='el_max_commitment')['row_violation']==3e-6

def test_scaled_residual():
    rows=extract_el_rows(example_lp(),SimpleNamespace(x=[3e-6,0,1],status=0,message='ok'),scenario='s',policy='p',target_step=1221,stage='primary')
    assert next(x for x in rows if x['row_name']=='el_max_commitment')['coefficient_scaled_residual']==pytest.approx(3e-6/80)

def test_no_result_solution_returns_empty():
    assert extract_el_rows(example_lp(),SimpleNamespace(x=None,status=2,message='bad'),scenario='s',policy='p',target_step=1221,stage='primary')==[]

def test_frozen_steps():
    assert CASES==(('load_plus_5pct',1221),('pv_minus_5pct',1215))

def test_unfrozen_margin_rejected():
    with pytest.raises(ValueError,match='freezes'):audit(margin_kw=.01)
