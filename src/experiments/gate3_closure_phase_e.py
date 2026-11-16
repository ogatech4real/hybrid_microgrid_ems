"""Phase E: forensic MILP plan suffix test, no controller changes.

Uses hindsight only for the offline oracle and its suffix. A one-step suffix
re-solve is contrasted with direct execution of the original plan's suffix.
"""
from __future__ import annotations
import argparse, hashlib, io, json
from pathlib import Path
import pandas as pd
from src.controllers.milp_deterministic import optimize
from src.experiments.gate3b_predictive import build_case, causal_forecast
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets
from src.experiments.gate3_closure_phase_c import load_previous, reconstruct
from src.sim.microgrid_simulator import step

KEYS=('p_bat_ch_kw','p_bat_dis_kw','p_el_kw','p_fc_kw','p_dg_kw','u_el','u_fc','u_dg')

def action(planrow):
    return {k:planrow[k] for k in KEYS}

def differences(a,b):
    return {k:float(a[k])-float(b[k]) for k in KEYS}

def certified_suffix(state,loads,pvs,prm,band,limit):
    try:
        s=optimize(state,loads,pvs,prm,time_limit_s=limit,**band)
        return {'status':'OPTIMAL_ZERO_SHED' if s.primary_unserved_kwh<=1e-5 else 'OPTIMAL_WITH_SHEDDING',
                'solver_certified':True,'primary_unserved_kwh':float(s.primary_unserved_kwh),
                'terminal_soc':float(s.planned[-1]['planned_soc']),'terminal_h2_kg':float(s.planned[-1]['planned_h2_kg'])}
    except RuntimeError as exc:
        msg=str(exc)
        return {'status':'SOLVER_INFEASIBLE' if 'infeasible' in msg.lower() else 'NOT_CERTIFIED',
                'solver_certified':False,'solver_message':msg}

def inspect_plan(state,solution,loads,pvs,prm,band,limit,label):
    if len(solution.planned)!=2: raise ValueError('Phase E requires exactly two planned hours')
    plan=solution.planned
    middle, first_ledger=step(state,float(loads[0]),float(pvs[0]),action(plan[0]),prm)
    terminal, second_ledger=step(middle,float(loads[1]),float(pvs[1]),action(plan[1]),prm)
    predicted_middle=plan[0];predicted_terminal=plan[1]
    errs={'middle_soc':float(middle.battery.soc-predicted_middle['planned_soc']),
          'middle_h2_kg':float(middle.h2.m_kg-predicted_middle['planned_h2_kg']),
          'terminal_soc':float(terminal.battery.soc-predicted_terminal['planned_soc']),
          'terminal_h2_kg':float(terminal.h2.m_kg-predicted_terminal['planned_h2_kg'])}
    for prefix,ledger,pr in [('first',first_ledger,plan[0]),('suffix',second_ledger,plan[1])]:
        for k in KEYS:errs[prefix+'_'+k]=float(ledger[k]-pr[k])
        errs[prefix+'_unserved_kw']=float(ledger['p_unserved_kw']-pr['predicted_unserved_kw'])
    rows=[]
    for hour,(led,pr,observed) in enumerate(((first_ledger,plan[0],middle),(second_ledger,plan[1],terminal))):
        rows.append({'policy':label,'lead':hour,'actual_load_kw':float(loads[hour]),'actual_pv_kw':float(pvs[hour]),
                     'predicted_soc':float(pr['planned_soc']),'executed_soc':float(observed.battery.soc),
                     'predicted_h2_kg':float(pr['planned_h2_kg']),'executed_h2_kg':float(observed.h2.m_kg),
                     'executed_unserved_kw':float(led['p_unserved_kw']),
                     'predicted_unserved_kw':float(pr['predicted_unserved_kw']),
                     **{'requested_'+k:float(pr[k]) for k in KEYS},
                     **{'executed_'+k:float(led[k]) for k in KEYS}})
    bounds={'soc_floor':band['hard_terminal_soc_floor'], 'soc_ceiling':band['hard_terminal_soc_ceiling'],
            'h2_floor':band['hard_terminal_h2_floor_kg'], 'h2_ceiling':band['hard_terminal_h2_ceiling_kg']}
    status={'policy':label,'middle_soc':float(middle.battery.soc),'middle_h2_kg':float(middle.h2.m_kg),
            'middle_dg_on':int(middle.dg.u_on),'middle_dg_up_count':int(middle.dg.up_count),
            'middle_dg_down_count':int(middle.dg.down_count),
            'middle_el_on':int(middle.el.u_on),'middle_el_prev_kw':float(middle.el.p_prev),
            'middle_fc_on':int(middle.fc.u_on),'middle_fc_prev_kw':float(middle.fc.p_prev),
            'planned_terminal_soc':float(predicted_terminal['planned_soc']),
            'planned_terminal_h2_kg':float(predicted_terminal['planned_h2_kg']),
            'executed_terminal_soc':float(terminal.battery.soc),'executed_terminal_h2_kg':float(terminal.h2.m_kg),
            'terminal_soc_floor_gap':float(terminal.battery.soc-bounds['soc_floor']),
            'terminal_h2_floor_gap_kg':float(terminal.h2.m_kg-bounds['h2_floor']),
            'direct_suffix_terminal_within_bands':bool(bounds['soc_floor']<=terminal.battery.soc<=bounds['soc_ceiling'] and bounds['h2_floor']<=terminal.h2.m_kg<=bounds['h2_ceiling']),
            'max_abs_model_to_plant_difference':max(abs(x) for x in errs.values()),
            'suffix_reoptimisation':certified_suffix(middle,[float(loads[1])],[float(pvs[1])],prm,band,limit)}
    return status,rows,errs

def run(*,source=Path('results/gate3_closure_phase_b'),plant='P4',profile='evening_peak',offset=2496,hours=24,horizon=12,decision_step=2518,soc=.5,h2_target=2.,time_limit=12.,out=Path('results/gate3_closure_phase_e')):
    if plant!='P4' or hours<2 or offset<24 or horizon<1 or decision_step!=offset+hours-2 or time_limit<=0:
        raise ValueError('Phase E requires the penultimate decision and valid P4 settings')
    raw,files=load_previous(source); report=json.loads(raw)
    if tuple(report.get(k) for k in ('plant','profile','offset','hours','horizon'))!=(plant,profile,offset,hours,horizon):
        raise ValueError('Phase B source metadata mismatch')
    matches=[r for r in report['experimental_runs'] if abs(float(r['target_soc'])-soc)<1e-9 and abs(float(r['target_h2_kg'])-h2_target)<1e-9]
    if len(matches)!=1:raise ValueError('Expected exactly one matching target')
    prior=matches[0]
    name=f'soc_{soc:.3f}_h2_{h2_target:.3f}'.replace('.','p')+'_dispatch.csv'
    if name not in files:raise FileNotFoundError(name)
    trace=pd.read_csv(io.BytesIO(files[name])); prm,initial=build_case(plant)
    _,loads,pvs=load_case(profile=profile)
    states=reconstruct(trace,prm,initial,loads,pvs,offset)
    if decision_step not in states:raise ValueError('Missing penultimate decision state')
    state=states[decision_step]
    band=validate_targets(soc,h2_target,prm,float(prior['soc_slack']),float(prior['h2_slack_kg']))
    actual_load=loads[decision_step:decision_step+2].tolist();actual_pv=pvs[decision_step:decision_step+2].tolist()
    forecast_load=causal_forecast(loads,decision_step,2);forecast_pv=causal_forecast(pvs,decision_step,2)
    oracle=optimize(state,actual_load,actual_pv,prm,time_limit_s=time_limit,**band)
    causal=optimize(state,forecast_load,forecast_pv,prm,time_limit_s=time_limit,**band)
    reports=[];rows=[];errors=[]
    for label,sol,ll,pp in (('oracle_realised',oracle,actual_load,actual_pv),('causal_forecast_plan',causal,forecast_load,forecast_pv)):
        summary,rs,err=inspect_plan(state,sol,ll,pp,prm,band,time_limit,label)
        reports.append(summary);rows+=rs
        errors += [{'policy':label,'variable':k,'delta_executed_minus_predicted':v} for k,v in err.items()]
    # Rerun oracle action on the realised first hour; compare against trace.
    saved=trace.loc[trace.step_index==decision_step].iloc[0]
    logged={**{k:float(saved[k.replace('_kw','')+'_requested_kw']) for k in KEYS if k.startswith('p_')},
            **{k:int(saved[k]) for k in KEYS if k.startswith('u_')}}
    same_action=max(abs(v) for v in differences(oracle.action,logged).values())
    output=Path(out);output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(output/'plan_suffix_replay.csv',index=False)
    pd.DataFrame(errors).to_csv(output/'model_plant_differences.csv',index=False)
    pd.DataFrame([{'policy':r['policy'],**{k:v for k,v in r.items() if k!='suffix_reoptimisation'},**{'reoptim_'+k:v for k,v in r['suffix_reoptimisation'].items()}} for r in reports]).to_csv(output/'suffix_feasibility.csv',index=False)
    result={'status':'GATE3_CLOSURE_PHASE_E_PLAN_SUFFIX_AUDIT','source_sha256':hashlib.sha256(raw).hexdigest(),
            'trace_sha256':hashlib.sha256(files[name]).hexdigest(), 'decision_step':decision_step,
            'horizon_steps':2,'oracle_first_action_matches_logged_max_delta':same_action,
            'plans':reports,'comparison_scope':'planned-state versus realised/model-executed suffix; retrospective oracle is not causal',
            'existing_controller_modified':False,'fallback_or_relaxation_introduced':False,
            'validated_fuel_savings_claim_admissible':False,
            'interpretation_limit':'A direct simulator replay is not a complete MILP row certificate. Numerical tolerances and hidden inter-hour state may require a further row-level model audit.'}
    (output/'gate3_closure_phase_e_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/gate3_closure_phase_b'))
    p.add_argument('--plant',default='P4');p.add_argument('--profile',default='evening_peak')
    p.add_argument('--offset',type=int,default=2496);p.add_argument('--hours',type=int,default=24)
    p.add_argument('--horizon',type=int,default=12);p.add_argument('--decision-step',type=int,default=2518)
    p.add_argument('--soc',type=float,default=.5);p.add_argument('--h2-target',type=float,default=2.)
    p.add_argument('--time-limit',type=float,default=12.);p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_e'))
    run(**vars(p.parse_args()))
if __name__=='__main__':main()
