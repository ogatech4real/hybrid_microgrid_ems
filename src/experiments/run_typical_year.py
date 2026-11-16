"""Gate-1-compatible, causal interval replay of the *legacy* controllers.

Historical filename retained for CLI compatibility. This command DOES NOT
claim a full-year dataset or a genuine MPC implementation. It runs on the
validated available interval, with forecasts using only information known
at or before the decision time. Results are diagnostic, not paper evidence.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from .common import build, dataset
from .runner import run
from ..sim import kpis
from ..utils.config import load_config
from ..controllers.rule_based import RuleBasedConfig, decide as rule_decide
from ..controllers.mpc_deterministic import MPCConfig, solve_first_action as det_mpc
from ..controllers.mpc_risk import RiskMPCConfig, solve_first_action as risk_mpc
from ..controllers.forecast_scenarios import ScenarioConfig
from ..forecasting.forecasters import ForecastConfig, make_forecaster


def make_replay_controller(cfg, prm, df, which: str):
    """Construct a controller with NO future data leakage.

    At interval i actual load/PV are known to the supervisory controller;
    forecast steps 1..H-1 are derived exclusively from observations <i.
    This is the same assumption as the earlier paper-mode driver, without
    the obsolete interface references in the old one-controller runner.
    """
    H = int(cfg['control']['horizon_steps'])
    if H < 1:
        raise ValueError('control.horizon_steps must be positive')
    rb = RuleBasedConfig(**cfg['control']['rule_based'])
    if which == 'rule':
        return lambda st, ld, pv, i: rule_decide(st, ld, pv, prm, rb)

    w = cfg['control']['weights']
    fore_cfg = ForecastConfig(**cfg['forecasting'])
    pv_forecaster, ld_forecaster = make_forecaster(fore_cfg), make_forecaster(fore_cfg)
    history_needed = max(2, int(fore_cfg.lags) + 5)

    def forecasts(i, ld, pv):
        if i < history_needed:
            # Startup fallback: known current observation only. No future data.
            return np.full(H, pv), np.full(H, ld)
        hist = df.iloc[max(0, i - int(fore_cfg.window)):i]
        pv_hat = np.asarray(pv_forecaster.forecast(hist['pv_kw'], H), dtype=float)
        ld_hat = np.asarray(ld_forecaster.forecast(hist['load_kw'], H), dtype=float)
        pv_hat = np.pad(pv_hat[:H], (0, max(0, H - len(pv_hat))), mode='edge')
        ld_hat = np.pad(ld_hat[:H], (0, max(0, H - len(ld_hat))), mode='edge')
        # Index 0 is the current measurement, never the forecast.
        pv_hat[0], ld_hat[0] = pv, ld
        return np.clip(pv_hat, 0, None), np.clip(ld_hat, 0, None)

    if which == 'mpc':
        mcfg = MPCConfig(H, float(w['diesel']), float(w['curtailment']), float(w['unmet_load']))
        def controller(st, ld, pv, i):
            hp, hl = forecasts(i, ld, pv)
            return det_mpc(st, hp, hl, prm, mcfg)
        return controller
    if which == 'risk_mpc':
        r = cfg['control']['risk_mpc']
        sc = ScenarioConfig(n=int(r['scenario_count']), pv_sigma=float(r['pv_error_sigma']),
                            load_sigma=float(r['load_error_sigma']),
                            pv_bias=float(r.get('pv_error_bias', 0.0)),
                            load_bias=float(r.get('load_error_bias', 0.0)),
                            seed=int(cfg.get('seed', 42)))
        rcfg = RiskMPCConfig(H=H, risk_epsilon=float(cfg['control']['risk_epsilon']),
                              w_diesel=float(w['diesel']), w_curt=float(w['curtailment']),
                              w_unmet=float(w['unmet_load']),
                              reserve_quantile=float(r['reserve_quantile']),
                              reserve_kwh_per_kw_deficit=float(r['reserve_kwh_per_kw_deficit']),
                              scenario=sc)
        def controller(st, ld, pv, i):
            hp, hl = forecasts(i, ld, pv)
            return risk_mpc(st, hp, hl, prm, rcfg)
        return controller
    raise ValueError(f'Unknown controller {which!r}')


def replay(config: str, controller: str, limit: int | None, output_dir: str) -> dict:
    cfg = load_config(config)
    prm, initial = build(cfg)
    df = dataset(cfg)
    if limit is not None:
        if limit <= 0:
            raise ValueError('--limit must be greater than zero')
        df = df.iloc[:limit].copy()
    fn = make_replay_controller(cfg, prm, df, controller)
    sim = run(df, prm, initial, fn)
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    sim.to_csv(dest / f'sim_{controller}.csv')
    dt = prm.dt_h
    metrics = {
        'controller': controller,
        'records': len(sim),
        'simulated_hours': len(sim) * dt,
        'full_year': False,  # not claimed; the dataset only covers ~289 days
        'diesel_fuel_l': float(sim['diesel_fuel_l'].sum()),
        'diesel_runtime_h': kpis.diesel_runtime(sim, dt),
        'unserved_energy_kwh': kpis.eens(sim, dt),
        'lolp_fraction': kpis.lolp(sim),
        'pv_curtailment_kwh': kpis.curtailment_kwh(sim, dt),
        'nonpv_dump_kwh': kpis.dump_energy_kwh(sim, dt),
        'battery_efc': kpis.battery_efc(sim, dt, prm.battery.e_kwh),
        'max_balance_residual_kw': float(sim['p_balance_error_kw'].abs().max()),
    }
    pd.Series(metrics, name='value').to_csv(dest / f'metrics_{controller}.csv', header=True)
    return metrics


def main():
    ap = argparse.ArgumentParser(description='Diagnostic, causal replay with verified Gate-1 plant (NOT publication results)')
    ap.add_argument('--config', required=True)
    ap.add_argument('--controller', choices=['rule', 'mpc', 'risk_mpc'], default='rule')
    ap.add_argument('--limit', type=int, default=None, help='Number of half-hour records for a quick smoke run')
    ap.add_argument('--output-dir', default='results/gate1_diagnostic', help='Separates Gate-1 results from archived paper outputs')
    args = ap.parse_args()
    m = replay(args.config, args.controller, args.limit, args.output_dir)
    for k, v in m.items():
        print(f'{k}={v}')
    print('WARNING: historical controllers are heuristic; this replay is not a validated MPC experiment.')


if __name__ == '__main__':
    main()
