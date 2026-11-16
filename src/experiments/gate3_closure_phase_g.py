"""Gate 3 closure Phase G: non-operational, strict-bound state-substitution feasibility screen.

Uses realised future weather only for forensic oracle tests. No controller changes.
"""
from __future__ import annotations
import argparse, copy, hashlib, io, json
from pathlib import Path
import pandas as pd
import src.controllers.milp_deterministic as milp
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets
from src.experiments.gate3_closure_phase_c import load_previous, reconstruct
from src.experiments.gate3_closure_phase_f import capture_solvers, suffix_vector, violations
from src.sim.microgrid_simulator import step

ACTION_KEYS=('p_bat_ch_kw','p_bat_dis_kw','p_el_kw','u_el','p_fc_kw','u_fc','p_dg_kw','u_dg')

def variant_state(base, *, h2_kg, el_prev_kw):
    s=copy.deepcopy(base)
    s.h2.m_kg=float(h2_kg)
    s.el.p_prev=float(el_prev_kw)
    return s

def classify(exc):
    message=str(exc)
    if 'infeasible' in message.lower():return 'SOLVER_INFEASIBLE'
    return 'NOT_CERTIFIED'

def probe(state, load, pv, prm, band, time_limit, suffix_names=None, suffix_vals=None):
    with capture_solvers() as captures:
        try:
            milp.optimize(state,[load],[pv],prm,time_limit_s=time_limit,**band)
            status='OPTIMAL'
            message=''
        except RuntimeError as exc:
            status=classify(exc)
            message=str(exc)
    if not captures:raise RuntimeError('No MILP constructed for sensitivity probe')
    primary=captures[0]
    result={'solver_status':status,'solver_message':message,'primary_status':primary['status']}
    if suffix_names is not None:
        two={'names':suffix_names,'x':suffix_vals}
        candidate=suffix_vector(two,primary)
        checks=violations(primary,candidate,'transferred_suffix')
        rows=sorted((r for r in checks if r['violation']>0),key=lambda x:x['violation'],reverse=True)
        result.update({'transferred_max_row_violation':max((r['violation'] for r in checks if r['kind']=='row'),default=0.),
                       'transferred_max_bound_violation':max((r['violation'] for r in checks if r['kind']=='bound'),default=0.),
                       'transferred_max_integrality_violation':max((r['violation'] for r in checks if r['kind']=='integer'),default=0.),
                       'top_violated_row_variables':'|'.join(r['variables'] for r in rows[:2])})
    return result

def audit(*,source=Path('results/gate3_closure_phase_b'),plant='P4',profile='evening_peak',offset=2496,hours=24,horizon=12,decision_step=2518,soc=.5,h2_target=2.,time_limit=12.,out=Path('results/gate3_closure_phase_g')):
    if plant!='P4' or decision_step!=offset+hours-2 or time_limit<=0:raise ValueError('Requires penultimate P4 decision and positive time limit')
    raw,files=load_previous(Path(source)); report=json.loads(raw)
    if (report['plant'],report['profile'],report['offset'],report['hours'],report['horizon'])!=(plant,profile,offset,hours,horizon):raise ValueError('Phase B metadata mismatch')
    runs=[r for r in report['experimental_runs'] if abs(r['target_soc']-soc)<1e-9 and abs(r['target_h2_kg']-h2_target)<1e-9]
    if len(runs)!=1:raise ValueError('Missing or duplicate target run')
    trace_name=f'soc_{soc:.3f}_h2_{h2_target:.3f}'.replace('.','p')+'_dispatch.csv'
    if trace_name not in files:raise FileNotFoundError(trace_name)
    trace=pd.read_csv(io.BytesIO(files[trace_name]));prm,initial=build_case(plant)
    _,loads,pvs=load_case(profile=profile)
    states=reconstruct(trace,prm,initial,loads,pvs,offset); before=states[decision_step]
    band=validate_targets(soc,h2_target,prm,runs[0]['soc_slack'],runs[0]['h2_slack_kg'])
    load=loads[decision_step:decision_step+2].tolist();pv=pvs[decision_step:decision_step+2].tolist()
    with capture_solvers() as original:
        original_plan=milp.optimize(before,load,pv,prm,time_limit_s=time_limit,**band)
    two=original[-1]
    executed,ledger=step(before,float(load[0]),float(pv[0]),{k:original_plan.planned[0][k] for k in ACTION_KEYS},prm)
    pred_h2=float(original_plan.planned[0]['planned_h2_kg'])
    pred_el=float(original_plan.planned[0]['p_el_kw'])
    realized_h2=float(executed.h2.m_kg)
    realized_el=float(executed.el.p_prev)
    rows=[]
    for h2_source,h2 in [('observed',realized_h2),('planned',pred_h2)]:
        for el_source,el in [('observed',realized_el),('planned',pred_el)]:
            state=variant_state(executed,h2_kg=h2,el_prev_kw=el)
            r=probe(state,float(load[1]),float(pv[1]),prm,band,time_limit,two['names'],two['x'])
            rows.append({'h2_source':h2_source,'el_prev_source':el_source,'h2_kg':h2,'el_prev_kw':el,
                         'counterfactual_diagnostic_only':h2_source!='observed' or el_source!='observed',**r})
    # Preserve the original hard terminal constraints. Numerical solver controls are not changed.
    output=Path(out);output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(output/'state_substitution_screen.csv',index=False)
    result={'status':'GATE3_CLOSURE_PHASE_G_STATE_SUBSTITUTION_DIAGNOSTIC',
            'source_sha256':hashlib.sha256(raw).hexdigest(),'trace_sha256':hashlib.sha256(files[trace_name]).hexdigest(),
            'decision_step':decision_step,'planned_h2_kg':pred_h2,'observed_h2_kg':realized_h2,
            'planned_el_prev_kw':pred_el,'observed_el_prev_kw':realized_el,
            'scenario_count':len(rows),'results':rows,
            'oracle_future_information_used':True,'controller_modified':False,
            'hard_terminal_constraints_relaxed':False,'solver_tolerances_modified':False,
            'validated_fuel_savings_claim_admissible':False,
            'interpretation_limit':'One-hour counterfactual state substitutions only. A change of solver outcome localizes sensitivity but does not establish physical root cause or validate an operational correction.'}
    (output/'gate3_closure_phase_g_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='results'},indent=2))
    print(pd.DataFrame(rows)[['h2_source','el_prev_source','solver_status','transferred_max_row_violation']].to_string(index=False))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/gate3_closure_phase_b'))
    p.add_argument('--plant',default='P4');p.add_argument('--profile',default='evening_peak')
    p.add_argument('--offset',type=int,default=2496);p.add_argument('--hours',type=int,default=24)
    p.add_argument('--horizon',type=int,default=12);p.add_argument('--decision-step',type=int,default=2518)
    p.add_argument('--soc',type=float,default=.5);p.add_argument('--h2-target',type=float,default=2.)
    p.add_argument('--time-limit',type=float,default=12.);p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_g'))
    audit(**vars(p.parse_args()))
if __name__=='__main__':main()
