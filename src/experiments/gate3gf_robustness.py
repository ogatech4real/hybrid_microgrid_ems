"""Gate 3G-F: isolated multi-window causal-forecast stress tests, no controller changes.

Bias is applied only to forecast leads >= 1. The first lead remains the measured
current observation. Results are exploratory and cannot substantiate physical savings.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from src.experiments import gate3gd_reserve as gd
from src.experiments.gate3c_comparison import load_case


def parse_offsets(value: str) -> tuple[int, ...]:
    numbers = tuple(int(x.strip()) for x in value.split(',') if x.strip())
    if not numbers or len(numbers) != len(set(numbers)) or any(n < 24 for n in numbers):
        raise ValueError('Offsets must be unique integers >= 24')
    return numbers


def biased_forecast(base_fn, measured_series, index, horizon, multiplier):
    """Keep the measured first lead intact; stress predictions of later leads only."""
    if not (math.isfinite(multiplier) and multiplier >= 0):
        raise ValueError('Invalid forecast multiplier')
    forecast = base_fn(measured_series, index, horizon).copy()
    forecast[1:] *= multiplier
    return forecast


def run_variant(*, offset, hours, horizon, soc, h2, load_bias, pv_bias,
                plant='P4', profile='evening_peak', time_limit=12.):
    actual_fn = gd.causal_forecast
    call_index = 0

    def stressed(series, index, n):
        nonlocal call_index
        # Gate 3G-D invokes load then PV exactly once for each decision.
        multiplier = load_bias if call_index % 2 == 0 else pv_bias
        call_index += 1
        return biased_forecast(actual_fn, series, index, n, multiplier)

    with patch.object(gd, 'causal_forecast', stressed):
        report, history = gd.replay_variant(plant=plant, profile=profile,
            offset=offset, hours=hours, horizon=horizon, soc=soc, h2=h2,
            time_limit=time_limit)
    if call_index != 2 * len(history) and report['status'] == 'COMPLETE':
        raise RuntimeError('Forecast call count deviated from gate3gd implementation')
    return report, history


def evaluate(*, offsets=(2496, 3500, 6000), hours=12, horizon=12,
             soc=.5, h2_targets=(0., 2.), profiles=('evening_peak',),
             scenarios=(('nominal', 1., 1.), ('load_high_pv_low', 1.15, .85),
                        ('load_low_pv_high', .85, 1.15)),
             plant='P4', time_limit=12., out=Path('results/gate3gf_robustness')):
    if not offsets or not h2_targets or not profiles or not scenarios:
        raise ValueError('Empty experiment grid')
    if hours < 1 or horizon < 1 or time_limit <= 0 or plant != 'P4':
        raise ValueError('Invalid run settings')
    for label, lb, pb in scenarios:
        if not label or not all(math.isfinite(x) and x >= 0 for x in (lb, pb)):
            raise ValueError('Invalid scenarios')
    for profile in profiles:
        _, loads, _ = load_case(profile=profile)
        if any(offset < 24 or offset + hours > len(loads) for offset in offsets):
            raise ValueError('Offset outside valid history or simulation window')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for profile in profiles:
        for offset in offsets:
            for h2 in h2_targets:
                for label, lb, pb in scenarios:
                    report, history = run_variant(offset=offset, hours=hours,
                        horizon=horizon, soc=soc, h2=h2, load_bias=lb,
                        pv_bias=pb, plant=plant, profile=profile,
                        time_limit=time_limit)
                    # Keep the original Gate 3G-D strict flag and separately document
                    # micro-scale departures from its 1e-7 boundary tolerance.
                    boundary_near = (report['status']=='COMPLETE' and not report['joint_target_met']
                        and abs(report['terminal_battery_soc']-soc) <= .005 + 1e-6
                        and max(0., abs(report['terminal_h2_kg']-h2)-.25) <= 1e-6)
                    rows.append(dict(profile=profile, offset=offset, scenario=label,
                        load_forecast_multiplier=lb, pv_forecast_multiplier=pb,
                        target_soc=soc, target_h2_kg=h2,
                        status=report['status'], strict_joint_target_met=report['joint_target_met'],
                        numerical_boundary_near=boundary_near, completed_steps=report['completed_steps'],
                        requested_steps=hours, joint_target_met=report['joint_target_met'],
                        zero_engineering_shed=(report['engineering_unserved_kwh'] is not None and
                            report['engineering_unserved_kwh'] <= .001),
                        engineering_unserved_kwh=report['engineering_unserved_kwh'],
                        generic_fuel_l_DIAGNOSTIC_ONLY=report['generic_fuel_l_DIAGNOSTIC_ONLY'] if report['status']=='COMPLETE' else None,
                        battery_throughput_kwh=sum(float(r['bat_throughput_kwh']) for r in history) if report['status']=='COMPLETE' else None,
                        pv_curtailment_kwh=sum(float(r['p_pv_curt_kw']) for r in history) if report['status']=='COMPLETE' else None,
                        terminal_soc=report['terminal_battery_soc'],
                        terminal_h2_kg=report['terminal_h2_kg'],
                        failure_step=report['failure']['step_index'] if report['failure'] else None,
                        failure_class=report['failure']['classification'] if report['failure'] else None,
                        max_balance_residual_kw=report['max_balance_residual_kw']))
    df = pd.DataFrame(rows)
    df.to_csv(out/'gate3gf_run_matrix.csv', index=False)
    summary = {'status':'GATE3GF_MULTIWINDOW_FORECAST_STRESS_DIAGNOSTIC',
        'plant':plant,'offsets':list(offsets),'profiles':list(profiles),
        'hours_per_run':hours, 'horizon':horizon,'target_soc':soc,
        'total_runs':len(rows),
        'complete_runs':int((df.status=='COMPLETE').sum()),
        'joint_target_compliant_runs':int(((df.status=='COMPLETE') & df.joint_target_met).sum()),
        'stopped_runs':int((df.status!='COMPLETE').sum()),
        'forecast_policy':'Lead 0 measured and unmodified; future leads scaled from past-only forecasts. Realised plant inputs unchanged.',
        'comparability':'Independent fresh initial states per window; NOT contiguous multi-window trajectories. No joint endpoint matched baseline claim.',
        'validated_fuel_savings_claim_admissible':False,
        'physical_degradation_estimated':False,
        'limitations':'Synthetic inputs and generic diesel coefficients. Forecast stress uses deterministic multiplicative bias, not empirically calibrated forecast errors. No independent physical validation.'}
    (out/'gate3gf_verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--offsets',default='2496,3500,6000',help='Comma-separated independent windows')
    p.add_argument('--hours',type=int,default=12)
    p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--soc',type=float,default=.5)
    p.add_argument('--h2-targets',type=float,nargs='+',default=[0.,2.])
    p.add_argument('--profiles',nargs='+',default=['evening_peak'],choices=['flat','evening_peak','dual_peak'])
    p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--out',type=Path,default=Path('results/gate3gf_robustness'))
    a=vars(p.parse_args());a['offsets']=parse_offsets(a['offsets'])
    print(json.dumps(evaluate(**a),indent=2))

if __name__=='__main__':main()
