import numpy as np
import pytest
from src.experiments.gate3_closure_phase_n import inspect_snapshot

def snap(power=4.9999997):
    return dict(names=('fc[0]','uf[0]','h2[0]'),x=np.array([power,1.,0.]),rows=[({0:1.,1:-5.},0.,float('inf')),({2:1.,0:.06},.3,.3)])

def test_minimum_row_detection():
    rows,v=inspect_snapshot(snap(),5.,.06,1.); assert rows[0]['row_type']=='FC_MIN_COMMITMENT';assert v['fc_min_violation_kw']==pytest.approx(3e-7)

def test_h2_balance_identified():
    rows,_=inspect_snapshot(snap(),5.,.06,1.);assert rows[1]['row_type']=='HYDROGEN_TRANSITION'

def test_zero_violation_at_minimum():
    rows,v=inspect_snapshot(snap(5.),5.,.06,1.);assert v['fc_min_violation_kw']==0.

def test_no_secondary_solution():
    s=snap();s['x']=None
    with pytest.raises(RuntimeError):inspect_snapshot(s,5.,.06,1.)

def test_missing_minimum_constraint():
    s=snap();s['rows']=s['rows'][1:]
    with pytest.raises(RuntimeError):inspect_snapshot(s,5.,.06,1.)
