import json
import pandas as pd
import pytest
from pathlib import Path
from src.experiments.gate2d_plant_baselines import (
    FY24_DIESEL_GENERATION_KWH, build, experiment_freeze, fuel_anchor_curve)


def test_single_generator_year_limit():
    for intercept in (0, 3, 6):
        with pytest.raises(ValueError, match='8760'):
            fuel_anchor_curve(intercept, 60)


def test_operating_hours_boundary():
    threshold = FY24_DIESEL_GENERATION_KWH / 8760
    assert fuel_anchor_curve(0, threshold)['implied_operating_hours'] == pytest.approx(8760)
    with pytest.raises(ValueError, match='8760'):
        fuel_anchor_curve(0, threshold - 0.1)


def test_feasible_examples():
    for output in (100, 140):
        for intercept in (0, 3, 6):
            assert fuel_anchor_curve(intercept, output)['implied_operating_hours'] <= 8760


def test_comparators_hold_pv_constant():
    freeze = experiment_freeze()
    plants = freeze['plant_parameters']
    assert len(freeze['primary_plant_ids']) == 3
    assert {plants[p]['pv_kw'] for p in freeze['primary_plant_ids']} == {400}
    assert plants['P2_pv400_battery400']['battery_kwh'] == plants['P4_pv400_battery400_h2_100']['battery_kwh']
    assert freeze['fuel_curve_identified'] is False


def test_build_emits_exclusions_and_freeze(tmp_path):
    root = Path(__file__).resolve().parents[2]
    build(root/'data/external/public_monthly_sales.csv',
          root/'data/external/shageluk_nsrdb_polar_2019.csv', tmp_path)
    accepted = pd.read_csv(tmp_path/'fy2024_diesel_aggregate_identifiability.csv')
    rejected = pd.read_csv(tmp_path/'fy2024_diesel_rejected_assumptions.csv')
    assert len(accepted) == 6 and len(rejected) == 3
    assert (accepted.implied_operating_hours <= 8760).all()
    assert set(rejected.assumed_mean_on_kw) == {60}
    assert json.loads((tmp_path/'gate2d_experiment_freeze.json').read_text())['case_year'] == 2019
