import pandas as pd
import pytest
from src.data.ukdale_verified import read_mains_active_power, aggregate_community
from src.experiments.gate2_resource_audit import assess


def test_ukdale_active_power_not_apparent_or_voltage(tmp_path):
    p=tmp_path/'mains.dat'
    p.write_text('1363547563.1 337.88 431.04 240.15\n')
    x=read_mains_active_power(p,freq='1s',minimum_coverage=1.0)
    assert x.dropna().iloc[0]==pytest.approx(.33788)


def test_ukdale_incomplete_window_is_missing(tmp_path):
    p=tmp_path/'mains.dat';p.write_text('1363547563 100 110 230\n')
    x=read_mains_active_power(p,freq='30min',minimum_coverage=.95)
    assert x.isna().all()


def test_ukdale_aggregate_requires_common_observations():
    a=pd.Series([1,2],index=pd.date_range('2020-01-01',periods=2,freq='h',tz='UTC'))
    b=pd.Series([3,4],index=a.index)
    out=aggregate_community([a,b],feeder_multiplier=2)
    assert out.iloc[0]==8


def test_resource_balance_screening(legacy_dataset_config):
    cfg=legacy_dataset_config
    _,screen,_=assess(cfg,pv_factors=(1.0,2.0))
    assert len(screen)==2
    for _,r in screen.iterrows():
        assert r.pv_energy_mwh-r.load_energy_mwh==pytest.approx(r.instantaneous_surplus_mwh-r.instantaneous_deficit_mwh,abs=1e-6)
    assert screen.iloc[1].instantaneous_surplus_mwh>=screen.iloc[0].instantaneous_surplus_mwh
