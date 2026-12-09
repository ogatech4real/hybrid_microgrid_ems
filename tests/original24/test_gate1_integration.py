"""Gate 1 integration regression: complete data->legacy controller->plant->KPI pipeline.

These tests establish executability of the historical heuristic controllers,
not their claimed MPC optimisation or scientific superiority.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from src.experiments.common import build, dataset
from src.experiments.run_typical_year import make_replay_controller
from src.experiments.runner import run
from src.sim import kpis


@pytest.mark.parametrize('controller', ['rule', 'mpc', 'risk_mpc'])
def test_legacy_controller_executes_physically_balanced_trajectory(controller, legacy_dataset_config):
    cfg = legacy_dataset_config
    prm, st = build(cfg)
    df = dataset(cfg).iloc[:80].copy()
    decision = make_replay_controller(cfg, prm, df, controller)
    result = run(df, prm, st, decision)
    assert len(result) == 80
    assert not result.isna().any().any()
    assert np.isfinite(result.to_numpy(dtype=float)).all()
    assert float(result['p_balance_error_kw'].abs().max()) < 1e-6
    assert (result['p_pv_curt_kw'] >= 0).all()
    assert (result['p_pv_curt_kw'] <= result['pv_kw'] + 1e-6).all()
    assert (result.loc[result['pv_kw'] < 1e-9, 'p_pv_curt_kw'] < 1e-8).all()
    assert (result['p_unserved_kw'] <= result['load_kw'] + 1e-7).all()
    assert kpis.eens(result, prm.dt_h) >= 0
    assert kpis.dump_energy_kwh(result, prm.dt_h) >= 0
    assert 0 <= kpis.lolp(result) <= 1
    assert 0 <= kpis.battery_efc(result, prm.dt_h, prm.battery.e_kwh)


def test_replay_forecast_has_no_future_observation_leakage(legacy_dataset_config):
    cfg = legacy_dataset_config
    prm, initial = build(cfg)
    df = dataset(cfg).iloc[:96].copy()
    modified = df.copy()
    # Alter all observations beyond a cutoff; prior decisions must stay equal.
    cutoff = 70
    modified.iloc[cutoff:, modified.columns.get_loc('pv_kw')] = 0
    modified.iloc[cutoff:, modified.columns.get_loc('load_kw')] = 500
    for controller in ('mpc', 'risk_mpc'):
        first = make_replay_controller(cfg, prm, df, controller)
        second = make_replay_controller(cfg, prm, modified, controller)
        st1, st2 = build(cfg)[1], build(cfg)[1]
        for i in range(cutoff):
            ld = float(df.iloc[i]['load_kw'])
            pv = float(df.iloc[i]['pv_kw'])
            assert first(st1, ld, pv, i) == second(st2, ld, pv, i)
            # We need only causal dispatch equality; independent plant checks
            # are covered in the integration trajectory tests above.
