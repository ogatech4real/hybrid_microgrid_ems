import numpy as np
import pandas as pd
import pytest
from src.experiments.gate2c_adequacy import pv_tilted_kw,dispatch_screen,longest_deficit_run,solar_position_approx


def solar(n=24):
    idx=pd.date_range('2019-06-21',periods=n,freq='h',tz='UTC')
    return pd.DataFrame({'GHI':np.full(n,400.),'DNI':np.full(n,500.),
                         'DHI':np.full(n,100.),'Temperature':np.full(n,5.)},index=idx)

def test_solar_position_bounds():
    x,*_=solar_position_approx(solar().index)
    assert np.all((0<=x)&(x<=1))

def test_zero_irradiance():
    s=solar();s[['GHI','DNI','DHI']]=0
    assert np.allclose(pv_tilted_kw(s,100),0)

def test_pv_rating_cap():
    assert pv_tilted_kw(solar(),100).between(0,100).all()

def test_pv_bad_tilt():
    with pytest.raises(ValueError):pv_tilted_kw(solar(),100,-5)

def test_pv_positive():
    assert pv_tilted_kw(solar(),100).sum()>0

def test_deficit_run():
    assert longest_deficit_run(np.array([1,1,1,1,1]),np.array([0,0,2,0,0]))==2

def test_no_storage_residual():
    idx=solar().index
    d=dispatch_screen(pd.Series(np.full(24,10.),index=idx),pd.Series(np.zeros(24),index=idx))
    assert d['residual_diesel_like_mwh']==pytest.approx(.24)
    assert d['residual_hours']==24

def test_battery_conservation_round_trip():
    idx=pd.date_range('2019-01-01',periods=2,freq='h',tz='UTC')
    l=pd.Series([0.,9.],index=idx);pv=pd.Series([10.,0.],index=idx)
    d=dispatch_screen(l,pv,battery_kwh=50,initial_soc=.5)
    assert d['battery_charged_mwh']==pytest.approx(.01)
    assert d['battery_discharged_mwh']==pytest.approx(.009)
    assert d['residual_diesel_like_mwh']==pytest.approx(0,abs=1e-12)

def test_h2_requires_surplus():
    idx=solar().index
    d=dispatch_screen(pd.Series(np.full(24,100.),index=idx),pd.Series(np.zeros(24),index=idx),h2_kg=200)
    assert d['h2_generated_kg']==0 and d['fuelcell_output_mwh']==0

def test_h2_electrolysis_and_fuelcell():
    idx=pd.date_range('2019-01-01',periods=2,freq='h',tz='UTC')
    d=dispatch_screen(pd.Series([0.,10.],index=idx),pd.Series([55.,0.],index=idx),h2_kg=10)
    assert d['h2_generated_kg']==pytest.approx(1.)
    assert d['fuelcell_output_mwh']==pytest.approx(.01)
    assert d['h2_final_kg']==pytest.approx(1.-10/18)

def test_invalid_load():
    idx=solar().index
    with pytest.raises(ValueError):dispatch_screen(pd.Series([-1.]*24,index=idx),pd.Series([0.]*24,index=idx))
