import pandas as pd
import pytest
from src.experiments.gate3ge_audit import check,metrics

def data():
    return pd.DataFrame(dict(step_index=[3,4],timestamp_utc=['2019-01-01T00:00:00Z','2019-01-01T01:00:00Z'],soc=[.5,.495],h2_kg=[0.0,0.0],diesel_fuel_l=[1,2],p_unserved_kw=[0,0],p_balance_error_kw=[0.0,0.0],p_pv_curt_kw=[1,2],bat_throughput_kwh=[2,3],h2_produced_kg=[0,0],h2_consumed_kg=[0,0]))
def test_valid():
    assert len(check(data(),'a',2))==2
def test_gap():
    d=data();d.loc[1,'step_index']=5
    with pytest.raises(ValueError):check(d,'a',2)
def test_balance():
    d=data();d.loc[0,'p_balance_error_kw']=.01
    with pytest.raises(ValueError):check(d,'a',2)
def test_target():
    m=metrics(data(),'a',.5,0,.005,.25)
    assert m['joint_target_met'] and m['generic_fuel_l_DIAGNOSTIC_ONLY']==3
def test_negative():
    d=data();d.loc[0,'h2_kg']=-.01
    with pytest.raises(ValueError):check(d,'a',2)
