"""Gate 3 Phase I: experimental forecast headroom qualification (not production control).

Baseline vs candidate use identical measured demand/PV and true plant states. The
candidate adds an explicit small nonnegative *planning-only* demand margin,
not extra actual consumption, and never relaxes the hard terminal reserve bands.
Stopped runs are failures, not completed performance comparisons.
"""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import pandas as pd
from src.controllers.milp_deterministic import optimize
from src.experiments.gate3b_predictive import build_case, causal_forecast
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets
from src.sim.microgrid_simulator import step

DEFAULT_OFFSETS=(1000,2496,6000)

def planning_inputs(loads,pvs,t,n,margin_kw):
    if margin_kw < 0: raise ValueError('Margin must be nonnegative')
    # The original measured current-hour load is retained. A planning guard is
    # added explicitly; it is not represented as a measured demand increase.
    fload=causal_forecast(loads,t,n).copy()
    fpv=causal_forecast(pvs,t,n)
    fload+=margin_kw
    return fload,fpv

def execute(*,prm,loads,pvs,offset,hours,horizon,band,margin_kw,time_limit):
    _,state=build_case('P4')
    trace=[];failure=None
    for t in range(offset,offset+hours):
        remaining=offset+hours-t
        n=min(horizon,remaining)
        enforce=remaining<=horizon
        forecast_load,forecast_pv=planning_inputs(loads,pvs,t,n,margin_kw)
        try:
            sol=optimize(state,forecast_load,forecast_pv,prm,time_limit_s=time_limit,
                         **(band if enforce else {}))
            if sol.status!='optimal':
                raise RuntimeError(f'Uncertified solver status: {sol.status}')
            next_state,ledger=step(state,float(loads[t]),float(pvs[t]),sol.action,prm)
            if abs(ledger['p_balance_error_kw'])>1e-6:
                raise ArithmeticError('Power balance failed')
            # Guard against material optimizer/plant discrepancy; record tiny
            # discretionary clipping explicitly instead of concealing it.
            mismatch=max(abs(float(ledger['soc'])-float(sol.planned[0]['planned_soc'])),
                         abs(float(ledger['h2_kg'])-float(sol.planned[0]['planned_h2_kg'])))
            if mismatch>1e-3:raise ArithmeticError('Large model/plant state mismatch')
        except (RuntimeError,ArithmeticError,ValueError) as e:
            failure={'step_index':t,'completed_steps':len(trace),'message':str(e)}
            break
        trace.append({'step_index':t,'terminal_enforced':enforce,'solver_status':sol.status,
           'planned_unserved_kw':sol.planned[0]['predicted_unserved_kw'],
           'el_requested_kw':sol.action['p_el_kw'],'el_executed_kw':ledger['p_el_kw'],
           'el_clipped_kw':sol.action['p_el_kw']-ledger['p_el_kw'],
           'soc':next_state.battery.soc,'h2_kg':next_state.h2.m_kg,
           'engineering_unserved_kwh':ledger['p_unserved_kw']*prm.dt_h,
           'diesel_l_diagnostic':ledger['diesel_fuel_l'],
           'balance_residual_kw':ledger['p_balance_error_kw']})
        state=next_state
    complete=len(trace)==hours and failure is None
    soc_met=complete and band['hard_terminal_soc_floor']-1e-9<=state.battery.soc<=band['hard_terminal_soc_ceiling']+1e-9
    h2_met=complete and band['hard_terminal_h2_floor_kg']-1e-9<=state.h2.m_kg<=band['hard_terminal_h2_ceiling_kg']+1e-9
    return {'status':('COMPLETE' if soc_met and h2_met else 'COMPLETE_TARGET_MISSED' if complete else 'STOPPED_UNCERTIFIED'),'completed_steps':len(trace),
            'failure':failure,'terminal_soc':state.battery.soc,'terminal_h2_kg':state.h2.m_kg,
            'joint_reserve_met':bool(soc_met and h2_met),
            'engineering_unserved_kwh':sum(x['engineering_unserved_kwh'] for x in trace),
            'el_clipping_kwh':sum(max(0,x['el_clipped_kw'])*prm.dt_h for x in trace),
            'generic_fuel_l_diagnostic':sum(x['diesel_l_diagnostic'] for x in trace)},trace

def audit(*,plant='P4',profile='evening_peak',offsets=DEFAULT_OFFSETS,hours=24,horizon=12,
          soc=.5,h2_target=2.,soc_slack=.005,h2_slack=.25,margin_kw=.001,
          time_limit=12.,out=Path('results/gate3_closure_phase_i')):
    if plant!='P4' or hours<1 or horizon<1 or time_limit<=0 or margin_kw<=0:
        raise ValueError('P4, positive duration and strictly positive candidate margin required')
    offsets=tuple(int(x) for x in offsets)
    if len(offsets)<2 or len(set(offsets))!=len(offsets):
        raise ValueError('At least two independent, distinct offsets required')
    prm,_=build_case(plant);idx,loads,pvs=load_case(profile=profile)
    if any(t<24 or t+hours>len(loads) for t in offsets):raise ValueError('Invalid window offset')
    band=validate_targets(soc,h2_target,prm,soc_slack,h2_slack)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    summaries=[];all_trace=[]
    for t in offsets:
        for name,headroom in [('unchanged',0.),('experimental_headroom',margin_kw)]:
            r,trace=execute(prm=prm,loads=loads,pvs=pvs,offset=t,hours=hours,horizon=horizon,
                             band=band,margin_kw=headroom,time_limit=time_limit)
            summaries.append({'offset':t,'policy':name,'margin_kw':headroom,**r})
            all_trace.extend({'offset':t,'policy':name,**x} for x in trace)
    pd.DataFrame(summaries).to_csv(out/'window_summary.csv',index=False)
    pd.DataFrame(all_trace).to_csv(out/'dispatch_trace.csv',index=False)
    pairs=[]
    for t in offsets:
        base=next(r for r in summaries if r['offset']==t and r['policy']=='unchanged')
        trial=next(r for r in summaries if r['offset']==t and r['policy']=='experimental_headroom')
        admissible=all(r['status']=='COMPLETE' and r['joint_reserve_met'] and r['engineering_unserved_kwh']<1e-7 for r in (base,trial))
        pairs.append({'offset':t,'both_complete_joint_and_reliable':admissible,
                      'unchanged_status':base['status'],'trial_status':trial['status'],
                      'fuel_difference_l_diagnostic_only':(base['generic_fuel_l_diagnostic']-trial['generic_fuel_l_diagnostic']) if admissible else None})
    pd.DataFrame(pairs).to_csv(out/'paired_admissibility.csv',index=False)
    result={'status':'GATE3_CLOSURE_PHASE_I_ISOLATED_CANDIDATE_EXPERIMENT',
            'plant':plant,'profile':profile,'offsets':offsets,'hours':hours,'horizon':horizon,
            'soc_target':soc,'h2_target_kg':h2_target,'candidate_margin_kw':margin_kw,
            'strategy':'planning-only additive forecast load headroom, not physical demand and not solver tolerance change',
            'windows':summaries,'pairs':pairs,'controller_modified':False,'plant_modified':False,
            'terminal_constraints_relaxed':False,'forecast_uses_realised_future':False,
            'validated_fuel_savings_claim_admissible':False,'candidate_production_qualified':False,
            'limitation':'Synthetic plant; one margin value and limited independent windows. Incomplete trials cannot be compared on fuel. Pilot diagnostic, not deployable correction.'}
    (out/'gate3_closure_phase_i_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('windows','pairs')},indent=2))
    print(pd.DataFrame(summaries)[['offset','policy','status','completed_steps','joint_reserve_met','engineering_unserved_kwh','el_clipping_kwh']].to_string(index=False))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plant',default='P4');p.add_argument('--profile',default='evening_peak')
    p.add_argument('--offsets',type=int,nargs='+',default=list(DEFAULT_OFFSETS))
    p.add_argument('--hours',type=int,default=24);p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--soc',type=float,default=.5);p.add_argument('--h2-target',type=float,default=2.)
    p.add_argument('--soc-slack',type=float,default=.005);p.add_argument('--h2-slack',type=float,default=.25)
    p.add_argument('--margin-kw',type=float,default=.001);p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_i'))
    audit(**vars(p.parse_args()))
if __name__=='__main__':main()
