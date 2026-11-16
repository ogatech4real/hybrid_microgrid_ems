"""Gate 4E: read-only first-transition diagnostic of Gate 4D offset 5200.

Uses the exact Gate 4D controller calls and physical plant. No tuning or correction.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from src.experiments import gate4d_uncertainty_excitation as g4d
from src.experiments.gate3_closure_phase_k import stress_trajectories
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case


def _scalar(v):
    try:
        n=float(v)
        return n if math.isfinite(n) else str(v)
    except (TypeError,ValueError):
        return str(v)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(*,out=Path('results/gate4e_first_transition_audit'),time_limit=12.):
    if time_limit<=0 or not math.isfinite(time_limit):
        raise ValueError('time_limit must be positive and finite')
    prm,_=build_case('P4')
    _,load,pv=load_case(profile='evening_peak')
    stressed_load,stressed_pv=stress_trajectories(load,pv,1.05,1.)
    offset=5200
    captured=[]
    first_failures=[]
    original_step=g4d.step
    original_regular=g4d.optimize_executable
    original_adaptive=g4d.optimize_adaptive_executable
    context={}

    def save_solution(sol,fore_load,fore_pv,policy):
        context['sol']=sol
        context['forecast_load_kw']=_scalar(fore_load[0])
        context['forecast_pv_kw']=_scalar(fore_pv[0])
        context['policy']=policy

    def regular(state,fl,fp,params,**kwargs):
        sol,certificate=original_regular(state,fl,fp,params,**kwargs)
        save_solution(sol,fl,fp,context['run_policy'])
        return sol,certificate

    def adaptive(state,fl,fp,params,**kwargs):
        sol,certificate,decision=original_adaptive(state,fl,fp,params,**kwargs)
        save_solution(sol,fl,fp,context['run_policy'])
        return sol,certificate,decision

    def diagnostic_step(state,load_kw,pv_kw,action,params):
        next_state,ledger=original_step(state,load_kw,pv_kw,action,params)
        sol=context['sol']
        planned=sol.planned[0]
        pred_soc=float(planned['planned_soc'])
        pred_h2=float(planned['planned_h2_kg'])
        battery_error=float(next_state.battery.soc)-pred_soc
        h2_error=float(next_state.h2.m_kg)-pred_h2
        record=dict(policy=context['run_policy'],step_index=context['step_index'],
            forecast_load_kw=context['forecast_load_kw'],forecast_pv_kw=context['forecast_pv_kw'],
            actual_load_kw=float(load_kw),actual_pv_kw=float(pv_kw),
            forecast_net_kw=context['forecast_load_kw']-context['forecast_pv_kw'],
            actual_net_kw=float(load_kw)-float(pv_kw),
            net_error_kw=(float(load_kw)-float(pv_kw))-(context['forecast_load_kw']-context['forecast_pv_kw']),
            prior_soc=float(state.battery.soc),prior_h2_kg=float(state.h2.m_kg),
            predicted_soc=pred_soc,executed_soc=float(next_state.battery.soc),soc_error=battery_error,
            predicted_h2_kg=pred_h2,executed_h2_kg=float(next_state.h2.m_kg),h2_error_kg=h2_error,
            state_mismatch=max(abs(battery_error),abs(h2_error)),
            balance_error_kw=_scalar(ledger.get('p_balance_error_kw',float('nan'))),
            guard_exceeds_1e3=max(abs(battery_error),abs(h2_error))>1e-3,
            u_fc_requested=action.get('u_fc'),u_el_requested=action.get('u_el'),
            p_unserved_kw=_scalar(ledger.get('p_unserved_kw',0.)),
            )
        for key,value in action.items():
            record['requested_'+key]=_scalar(value)
        for key,value in ledger.items():
            if isinstance(value,(float,int,bool)):
                record['executed_'+key]=_scalar(value)
        captured.append(record)
        return next_state,ledger

    try:
        g4d.step=diagnostic_step
        g4d.optimize_executable=regular
        g4d.optimize_adaptive_executable=adaptive
        for policy in g4d.POLICIES:
            context.clear()
            context['run_policy']=policy
            # The wrapper observes the step index from the initial step and subsequent calls.
            context['step_index']=offset
            result,rows=g4d.run_case(prm,stressed_load,stressed_pv,offset,policy,time_limit,
                forecast_loads=load,forecast_pvs=pv)
            first_failures.append({'policy':policy,'status':result['status'],
                'completed_steps':result['completed_steps'],'failure':result['failure']})
    finally:
        g4d.step=original_step
        g4d.optimize_executable=original_regular
        g4d.optimize_adaptive_executable=original_adaptive

    # Only first requested transition is retained in report, even if a policy later fails.
    first=[]
    for policy in g4d.POLICIES:
        matches=[r for r in captured if r['policy']==policy]
        if matches:
            first.append(matches[0])
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if not first: raise RuntimeError('No physical first-hour transitions captured')
    fields=list(dict.fromkeys(k for r in first for k in r))
    with (out/'gate4e_first_transition.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(first)
    report={'status':'GATE4E_READ_ONLY_FIRST_TRANSITION_AUDIT',
            'stress':'load_plus_5pct','offset':offset,
            'policies_checked':len(first_failures),'first_transitions_captured':len(first),
            'first_transition_summary':[{k:r[k] for k in ('policy','net_error_kw','balance_error_kw',
                'soc_error','h2_error_kg','state_mismatch','guard_exceeds_1e3')} for r in first],
            'case_outcomes':first_failures,
            'controller_modified':False,'plant_modified':False,
            'solver_tolerances_modified':False,'reserve_policy_modified':False,
            'gate4_closed':False,
            'limitation':'Diagnostic records attempted first-hour execution; no correction or full 36-case replay.'}
    (out/'gate4e_verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('results/gate4e_first_transition_audit'))
    p.add_argument('--time-limit',type=float,default=12.)
    audit(**vars(p.parse_args()))

if __name__=='__main__':main()
