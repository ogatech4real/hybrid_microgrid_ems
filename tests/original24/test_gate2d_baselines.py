import numpy as np
import pandas as pd
import pytest
from src.experiments.gate2d_plant_baselines import (PLANTS,REFERENCE_L_PER_KWH,
    FY24_DIESEL_LITRES,FY24_DIESEL_GENERATION_KWH,fuel_anchor_curve,fuel_proxy_from_screen,build)

def test_reference_gallon_converted():
    assert np.isclose(REFERENCE_L_PER_KWH, 40957*3.785411784/558567)

def test_not_unique_fuel_curve():
    a=fuel_anchor_curve(0,100)
    b=fuel_anchor_curve(6,100)
    assert a['conditional_phi1_lph_per_kw'] != b['conditional_phi1_lph_per_kw']
    assert np.isclose(a['reconstructed_fy24_litres'],FY24_DIESEL_LITRES)
    assert np.isclose(b['reconstructed_fy24_litres'],FY24_DIESEL_LITRES)

def test_proxy_refuses_negative():
    with pytest.raises(ValueError):fuel_proxy_from_screen(-1,10)

def test_conditional_curve_rejects_infeasible():
    with pytest.raises(ValueError):fuel_anchor_curve(30,60)

def test_configs_distinct_hydrogen_comparator():
    assert any(p['h2_tank_kg'] for p in PLANTS)
    assert any(p['pv_kw']==400 and p['battery_kwh']==400 and p['h2_tank_kg']==0 for p in PLANTS)
    assert any(p['pv_kw']==400 and p['battery_kwh']==400 and p['h2_tank_kg']==100 for p in PLANTS)

def test_full_build(tmp_path):
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]
    df=build(root/'data/external/public_monthly_sales.csv',root/'data/external/shageluk_nsrdb_polar_2019.csv',tmp_path)
    assert len(df)==54
    assert df['residual_diesel_like_mwh'].ge(0).all()
    assert df['generator_nameplate_adequate_screen'].all()
    assert (tmp_path/'uncertainty_envelopes.csv').exists()
    assert (tmp_path/'fy2024_diesel_aggregate_identifiability.csv').exists()
