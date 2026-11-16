"""Gate 3G-G: non-invasive hourly realised-dispatch and forecast-response audit.

Runs the unchanged Gate 3G-F experimental controller, capturing executed commands
and plant outputs. No controller modifications, oracle lookahead, or savings claims.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from src.experiments import gate3gf_robustness as gf
from src.experiments import gate3gd_reserve as gd

SCENARIOS = (("nominal", 1., 1.), ("load_high_pv_low", 1.15, .85),
             ("load_low_pv_high", .85, 1.15))
POWER_FIELDS = ('p_dg_kw','p_bat_ch_kw','p_bat_dis_kw','p_el_kw','p_fc_kw',
                'p_pv_curt_kw','p_pv_used_kw','p_unserved_kw')

def boundary_class(soc, h2, target_soc, target_h2, strict, soc_slack=.005,
                   h2_slack=.25, eps=1e-6):
    """Preserve strict verdict, separately annotate floating-point boundary near-miss."""
    if not all(math.isfinite(float(x)) for x in (soc,h2,target_soc,target_h2)):
        return 'UNAVAILABLE'
    if strict:
        return 'STRICT_PASS'
    soc_short=max(0.,abs(soc-target_soc)-soc_slack)
    h2_short=max(0.,abs(h2-target_h2)-h2_slack)
    return 'NUMERICAL_NEAR_BOUNDARY_FAIL' if max(soc_short,h2_short)<=eps else 'MATERIAL_TARGET_FAIL'

def trace_variant(*, offset, hours, horizon, soc, h2, load_bias, pv_bias,
                  time_limit=12., profile='evening_peak'):
    """Capture plant-executed actions for each step while gf.run_variant governs forecasts."""
    executed=[]
    original_step=gd.step
    def traced_step(state, load, pv, action, prm):
        nxt, ledger=original_step(state,load,pv,action,prm)
        executed.append({'requested_'+key:float(action.get(key,0.)) for key in
                         ('p_dg_kw','p_bat_ch_kw','p_bat_dis_kw','p_el_kw','p_fc_kw')})
        return nxt, ledger
    with patch.object(gd,'step',traced_step):
        report, history=gf.run_variant(offset=offset,hours=hours,horizon=horizon,
            soc=soc,h2=h2,load_bias=load_bias,pv_bias=pv_bias,
            profile=profile,time_limit=time_limit)
    if len(executed)!=len(history):
        raise AssertionError('One executed action must correspond to each recorded step')
    rows=[]
    for row, command in zip(history,executed):
        assert row['solver_status']=='optimal' and row['hard_terminal_enforced']
        if abs(float(row['p_balance_error_kw']))>1e-6:
            raise ArithmeticError('Power balance exceeded validation limit')
        rows.append({**row,**command})
    return report,rows

def compare_scenarios(df):
    """Paired-hour differences relative to nominal; no causal attribution is asserted."""
    result=[]
    keys=['profile','offset','target_soc','target_h2_kg']
    for group, part in df.groupby(keys,sort=True):
        nominal=part[part.scenario=='nominal'].set_index('step_index')
        if nominal.empty: continue
        for scenario in sorted(set(part.scenario)-{'nominal'}):
            stress=part[part.scenario==scenario].set_index('step_index')
            for hour in nominal.index.intersection(stress.index):
                a=nominal.loc[hour]; b=stress.loc[hour]
                rec=dict(zip(keys,group));rec.update(scenario=scenario,step_index=int(hour))
                rec['same_realised_load_pv']=bool(abs(float(a.load_kw)-float(b.load_kw))<1e-9 and
                                               abs(float(a.pv_kw)-float(b.pv_kw))<1e-9)
                for field in (*POWER_FIELDS,'diesel_fuel_l','bat_throughput_kwh',
                              'h2_produced_kg','h2_consumed_kg','soc','h2_kg','u_dg','u_el','u_fc'):
                    rec['delta_'+field]=float(b[field])-float(a[field])
                result.append(rec)
    return pd.DataFrame(result)

def run(*, offsets=(2496,), hours=12,horizon=12,soc=.5,h2_targets=(0.,2.),
        profile='evening_peak',time_limit=12.,out=Path('results/gate3gg_audit')):
    if not offsets or not h2_targets or hours<1 or horizon<1 or time_limit<=0:
        raise ValueError('Invalid experiment grid')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    all_rows=[];run_rows=[]
    for offset in offsets:
        for h2 in h2_targets:
            for scenario,lb,pb in SCENARIOS:
                report,history=trace_variant(offset=offset,hours=hours,horizon=horizon,
                    soc=soc,h2=h2,load_bias=lb,pv_bias=pb,profile=profile,time_limit=time_limit)
                for row in history:
                    all_rows.append({'profile':profile,'offset':offset,'scenario':scenario,
                        'load_forecast_multiplier':lb,'pv_forecast_multiplier':pb,
                        'target_soc':soc,'target_h2_kg':h2,**row})
                compliance=boundary_class(report['terminal_battery_soc'],report['terminal_h2_kg'],
                    soc,h2,report['joint_target_met']) if report['status']=='COMPLETE' else 'INCOMPLETE'
                run_rows.append({'profile':profile,'offset':offset,'scenario':scenario,
                    'target_soc':soc,'target_h2_kg':h2,'status':report['status'],
                    'completed_steps':report['completed_steps'],
                    'strict_joint_target_met':report['joint_target_met'],
                    'terminal_classification':compliance,
                    'engineering_unserved_kwh':report['engineering_unserved_kwh'],
                    'fuel_l_generic_DIAGNOSTIC_ONLY':report['generic_fuel_l_DIAGNOSTIC_ONLY'],
                    'terminal_soc':report['terminal_battery_soc'],
                    'terminal_h2_kg':report['terminal_h2_kg'],
                    'failure':report['failure']})
    trace=pd.DataFrame(all_rows)
    trace.to_csv(out/'hourly_dispatch_trace.csv',index=False)
    comparisons=compare_scenarios(trace) if not trace.empty else pd.DataFrame()
    comparisons.to_csv(out/'paired_hour_differences.csv',index=False)
    run_df=pd.DataFrame(run_rows);run_df.to_csv(out/'scenario_summary.csv',index=False)
    all_measured_equal=bool(comparisons['same_realised_load_pv'].all()) if not comparisons.empty else None
    summary={'status':'GATE3GG_DISPATCH_MECHANISM_DIAGNOSTIC',
        'windows':list(offsets),'hours_per_run':hours,'target_soc':soc,
        'run_count':len(run_rows),'completed_runs':int((run_df.status=='COMPLETE').sum()),
        'strict_target_passes':int(run_df.strict_joint_target_met.sum()),
        'paired_hour_rows':len(comparisons),
        'all_paired_realised_inputs_identical':all_measured_equal,
        'mechanism_interpretation':'Paired executed-action deltas describe scheduling changes; do not independently prove their causal mechanism or optimality.',
        'reporting_policy':'Strict target flags unchanged. Near-boundary labels are supplementary only.',
        'validated_fuel_savings_claim_admissible':False,
        'limitations':'Synthetic case; biased historical forecasts, not empirical errors. No validated fuel curve or battery ageing. Fresh initial states per offset.'}
    (out/'gate3gg_verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--offsets',default='2496',help='Comma-separated offsets (single argument)')
    p.add_argument('--hours',type=int,default=12)
    p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--soc',type=float,default=.5)
    p.add_argument('--h2-targets',type=float,nargs='+',default=[0.,2.])
    p.add_argument('--profile',choices=['flat','evening_peak','dual_peak'],default='evening_peak')
    p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--out',type=Path,default=Path('results/gate3gg_audit'))
    args=vars(p.parse_args());args['offsets']=gf.parse_offsets(args['offsets'])
    print(json.dumps(run(**args),indent=2))
if __name__=='__main__': main()
