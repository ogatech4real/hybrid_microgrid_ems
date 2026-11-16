"""Gate 3 Closure Phase D: retrospective one-decision consistency audit.

The oracle uses realised future data solely for forensic comparison; it is NOT a
causal controller. No dispatch policy is modified. Never classify non-optimal as
physical infeasibility or use a stopped trajectory as a completed comparison.
"""
from __future__ import annotations
import argparse, hashlib, io, json
from pathlib import Path
import pandas as pd
from src.controllers.milp_deterministic import optimize
from src.experiments.gate3b_predictive import build_case, causal_forecast
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets
from src.experiments.gate3_closure_phase_c import load_previous, reconstruct, REQUEST
from src.sim.microgrid_simulator import step

ACTION_KEYS=('p_bat_ch_kw','p_bat_dis_kw','p_el_kw','p_fc_kw','p_dg_kw','u_el','u_fc','u_dg')

def action_from_trace(row):
    return {**{f'{k}_kw':float(row[f'{k}_requested_kw']) for k in REQUEST},
            **{k:int(row[k]) for k in ('u_el','u_fc','u_dg')}}

def action_deltas(reference, comparison):
    return {k:float(comparison[k])-float(reference[k]) for k in ACTION_KEYS}

def first_step_discrepancy(solution, ledger):
    p=solution.planned[0]
    return max(abs(float(ledger['soc'])-p['planned_soc']),
               abs(float(ledger['h2_kg'])-p['planned_h2_kg']),
               abs(float(ledger['p_unserved_kw'])-p['predicted_unserved_kw']),
               *(abs(float(ledger[k])-float(solution.action[k])) for k in ('p_dg_kw','p_fc_kw','p_el_kw')))

def run(*, source=Path('results/gate3_closure_phase_b'),plant='P4',profile='evening_peak',
        offset=2496,hours=24,horizon=12,decision_step=2518,soc=.5,h2_target=2.,
        time_limit=12.,out=Path('results/gate3_closure_phase_d')):
    if plant!='P4' or hours<2 or horizon<1 or offset<24 or not(offset<=decision_step<offset+hours) or time_limit<=0:
        raise ValueError('Invalid Phase D experiment settings')
    report_bytes, files=load_previous(source)
    report=json.loads(report_bytes)
    if (report.get('plant'),report.get('profile'),report.get('offset'),report.get('hours'),report.get('horizon')) != (plant,profile,offset,hours,horizon):
        raise ValueError('Phase B source metadata mismatch')
    matches=[r for r in report['experimental_runs'] if abs(float(r['target_soc'])-soc)<1e-9 and abs(float(r['target_h2_kg'])-h2_target)<1e-9]
    if len(matches)!=1:raise ValueError('Exactly one matching experimental run required')
    previous=matches[0]
    filename=f'soc_{soc:.3f}_h2_{h2_target:.3f}'.replace('.','p')+'_dispatch.csv'
    if filename not in files:raise FileNotFoundError(filename)
    trace=pd.read_csv(io.BytesIO(files[filename]))
    if len(trace)!=int(previous['completed_steps']) or decision_step not in set(trace.step_index):
        raise ValueError('Missing decision or inconsistent source trace')
    prm,initial=build_case(plant)
    _,loads,pvs=load_case(profile=profile)
    if offset+hours>len(loads):raise ValueError('Window exceeds data')
    states=reconstruct(trace,prm,initial,loads,pvs,offset)
    band=validate_targets(soc,h2_target,prm,float(previous['soc_slack']),float(previous['h2_slack_kg']))
    state=states[decision_step]
    remaining=offset+hours-decision_step
    n=min(remaining,horizon)
    enforce=(remaining<=horizon)
    kwargs=band if enforce else {}
    forecast_load=causal_forecast(loads,decision_step,n)
    forecast_pv=causal_forecast(pvs,decision_step,n)
    actual_load=loads[decision_step:decision_step+n].tolist()
    actual_pv=pvs[decision_step:decision_step+n].tolist()
    causal=optimize(state,forecast_load,forecast_pv,prm,time_limit_s=time_limit,**kwargs)
    oracle=optimize(state,actual_load,actual_pv,prm,time_limit_s=time_limit,**kwargs)
    logged=action_from_trace(trace.loc[trace.step_index==decision_step].iloc[0])
    recorded_deltas=action_deltas(logged,causal.action)
    max_logged_delta=max(abs(v) for v in recorded_deltas.values())
    causal_next,causal_ledger=step(state,float(loads[decision_step]),float(pvs[decision_step]),causal.action,prm)
    oracle_next,oracle_ledger=step(state,float(loads[decision_step]),float(pvs[decision_step]),oracle.action,prm)
    recorded_next=states[decision_step+1]
    recorded_transition_error=max(abs(recorded_next.battery.soc-causal_next.battery.soc),
                                  abs(recorded_next.h2.m_kg-causal_next.h2.m_kg))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    def action_row(label,sol,ledger,next_state):
        return {'policy':label,'decision_step':decision_step,
                'next_soc':float(next_state.battery.soc),'next_h2_kg':float(next_state.h2.m_kg),
                'planned_terminal_soc':float(sol.planned[-1]['planned_soc']),
                'planned_terminal_h2_kg':float(sol.planned[-1]['planned_h2_kg']),
                'planned_unserved_kwh':float(sol.primary_unserved_kwh),
                'first_step_model_plant_error':first_step_discrepancy(sol,ledger),
                **sol.action}
    pd.DataFrame([action_row('causal_reoptimised',causal,causal_ledger,causal_next),
                  action_row('offline_oracle',oracle,oracle_ledger,oracle_next)]).to_csv(out/'decision_action_comparison.csv',index=False)
    pd.DataFrame([{'lead':i,'time_index':decision_step+i,
                   'causal_load_kw':float(forecast_load[i]),'realised_load_kw':float(actual_load[i]),
                   'load_error_kw':float(forecast_load[i]-actual_load[i]),
                   'causal_pv_kw':float(forecast_pv[i]),'realised_pv_kw':float(actual_pv[i]),
                   'pv_error_kw':float(forecast_pv[i]-actual_pv[i])} for i in range(n)]).to_csv(out/'forecast_comparison.csv',index=False)
    def suffix_reachability(label,next_state):
        if remaining<=1:return {'policy':label,'status':'NO_SUFFIX','zero_shed_certified':None}
        try:
            sol=optimize(next_state,loads[decision_step+1:offset+hours].tolist(),
                         pvs[decision_step+1:offset+hours].tolist(),prm,
                         time_limit_s=time_limit,**band)
            return {'policy':label,'status':'OPTIMAL_ZERO_SHED' if sol.primary_unserved_kwh<=1e-5 else 'OPTIMAL_WITH_SHEDDING',
                    'zero_shed_certified':bool(sol.primary_unserved_kwh<=1e-5),
                    'planned_unserved_kwh':float(sol.primary_unserved_kwh),
                    'planned_soc':float(sol.planned[-1]['planned_soc']),
                    'planned_h2_kg':float(sol.planned[-1]['planned_h2_kg'])}
        except RuntimeError as exc:
            return {'policy':label,'status':'SOLVER_INFEASIBLE' if 'infeasible' in str(exc).lower() else 'NOT_CERTIFIED',
                    'zero_shed_certified':False,'message':str(exc)}
    suffix=[suffix_reachability('causal_executed',causal_next),
            suffix_reachability('offline_oracle_first_action',oracle_next)]
    pd.DataFrame(suffix).to_csv(out/'post_action_reachability.csv',index=False)
    oracle_plan_suffix_inconsistency=bool(remaining>1 and oracle.primary_unserved_kwh<=1e-5 and suffix[1]['status']!='OPTIMAL_ZERO_SHED')
    result={'status':'GATE3_CLOSURE_PHASE_D_RETROSPECTIVE_DECISION_AUDIT',
            'source_sha256':hashlib.sha256(report_bytes).hexdigest(),
            'trace_sha256':hashlib.sha256(files[filename]).hexdigest(),
            'decision_step':decision_step,'evaluation_endpoint_step':offset+hours,
            'horizon_steps':n,'hard_terminal_enforced':enforce,
            'historical_forecast_only_for_causal':True,'realised_future_only_for_offline_oracle':True,
            'source_run_status':previous['status'],'logged_reoptimised_action_max_delta_kw_or_binary':max_logged_delta,
            'recorded_poststate_reconstruction_max_error':recorded_transition_error,
            'causal_first_step_model_plant_error':first_step_discrepancy(causal,causal_ledger),
            'oracle_first_step_model_plant_error':first_step_discrepancy(oracle,oracle_ledger),
            'future_load_max_abs_forecast_error_kw':max((abs(float(forecast_load[i]-actual_load[i])) for i in range(1,n)),default=0.),
            'future_pv_max_abs_forecast_error_kw':max((abs(float(forecast_pv[i]-actual_pv[i])) for i in range(1,n)),default=0.),
            'causal_predicted_terminal_soc':float(causal.planned[-1]['planned_soc']),
            'causal_predicted_terminal_h2_kg':float(causal.planned[-1]['planned_h2_kg']),
            'oracle_predicted_terminal_soc':float(oracle.planned[-1]['planned_soc']),
            'oracle_predicted_terminal_h2_kg':float(oracle.planned[-1]['planned_h2_kg']),
            'post_action_reachability':suffix,
            'oracle_plan_suffix_inconsistency':oracle_plan_suffix_inconsistency,
            'next_diagnostic_priority':'Inspect stateful plant/MILP inter-hour commitments and numerical tolerances' if oracle_plan_suffix_inconsistency else 'Investigate verified model/forecast divergence',
            'causal_controller_modified':False,'fallback_or_relaxation_introduced':False,
            'validated_fuel_savings_claim_admissible':False,
            'interpretation_limit':'Retrospective oracle is not causal. Solver feasibility is model-relative. Alternate action and suffix do not prove a general controller benefit.'}
    (out/'gate3_closure_phase_d_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/gate3_closure_phase_b'))
    p.add_argument('--plant',default='P4')
    p.add_argument('--profile',default='evening_peak')
    p.add_argument('--offset',type=int,default=2496)
    p.add_argument('--hours',type=int,default=24)
    p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--decision-step',type=int,default=2518)
    p.add_argument('--soc',type=float,default=.5)
    p.add_argument('--h2-target',type=float,default=2.)
    p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_d'))
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
if __name__=='__main__':main()
