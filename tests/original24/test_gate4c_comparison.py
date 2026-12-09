from src.experiments.gate4c_comparison import POLICIES, STRESSES, OFFSETS, paired_admissibility, terminal_constraints
from src.experiments.gate3b_predictive import build_case
import pytest

def test_frozen_matrix():
    assert len(POLICIES)*len(STRESSES)*len(OFFSETS)==36

def test_three_policy_pairing():
    records=[dict(stress=s,offset=o,policy=p,strict_pass=True,status='COMPLETE',generic_fuel_l_diagnostic=1.)
             for s in STRESSES for o in OFFSETS for p in POLICIES]
    pairs=paired_admissibility(records)
    assert len(pairs)==12 and all(x['all_three_strict'] for x in pairs)

def test_inadmissible_fuel_suppressed():
    records=[dict(stress=s,offset=o,policy=p,strict_pass=not(s=='nominal' and o==1200 and p=='adaptive_release'),status='COMPLETE',generic_fuel_l_diagnostic=1.)
             for s in STRESSES for o in OFFSETS for p in POLICIES]
    pair=next(x for x in paired_admissibility(records) if x['stress']=='nominal' and x['offset']==1200)
    assert not pair['all_three_strict'] and pair['adaptive_minus_fixed_diesel_l']==''

def test_missing_arm_rejected():
    with pytest.raises(ValueError):paired_admissibility([])

def test_terminal_policy_distinction():
    prm,_=build_case('P4')
    assert terminal_constraints(prm,'fixed_2kg',1.75,12)['hard_terminal_h2_floor_kg']==1.75
    assert terminal_constraints(prm,'deterministic',0.,12)['hard_terminal_h2_floor_kg']==0.
    assert terminal_constraints(prm,'adaptive_release',.8,12)['hard_terminal_h2_floor_kg']==.8
