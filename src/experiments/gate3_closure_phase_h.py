"""Phase H: forensic dispatch reconciliation and strict-bound feasibility sensitivity.

Counterfactual state interpolation is not an operational correction. This module
never changes the optimiser, simulator, hard terminal band, or solver options.
"""
from __future__ import annotations
import argparse, hashlib, io, json
from pathlib import Path
import pandas as pd
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets
from src.experiments.gate3_closure_phase_c import load_previous, reconstruct
from src.experiments.gate3_closure_phase_g import variant_state, probe, ACTION_KEYS
from src.sim.microgrid_simulator import step
from src.controllers.milp_deterministic import optimize

ALPHAS = (0., .25, .5, .75, .9, .99, 1.)

def bus_deficit(action, load, pv, prm):
    """Predicted bus deficit, including compressor auxiliary power."""
    el=float(action['p_el_kw']);ue=float(action['u_el'])
    hprod=el*prm.electrolyzer.eta/prm.hydrogen.lhv_kwh_per_kg
    comp=prm.electrolyzer.aux_alpha_kw_per_kgph*hprod + prm.electrolyzer.aux_beta_kw*ue
    supply=pv+float(action['p_bat_dis_kw'])+float(action['p_fc_kw'])+float(action['p_dg_kw'])
    demand=load+float(action['p_bat_ch_kw'])+el+comp
    return demand-supply

def interpolate(a,b,alpha):
    if not 0 <= alpha <= 1:raise ValueError('Interpolation must lie in [0,1]')
    return a+alpha*(b-a)

def audit(*,source=Path('results/gate3_closure_phase_b'),plant='P4',profile='evening_peak',offset=2496,hours=24,horizon=12,decision_step=2518,soc=.5,h2_target=2.,time_limit=12.,out=Path('results/gate3_closure_phase_h')):
    if plant!='P4' or decision_step!=offset+hours-2 or time_limit<=0:raise ValueError('Penultimate P4 decision and positive time limit required')
    raw,files=load_previous(Path(source)); report=json.loads(raw)
    if (report['plant'],report['profile'],report['offset'],report['hours'],report['horizon'])!=(plant,profile,offset,hours,horizon):raise ValueError('Source metadata mismatch')
    runs=[r for r in report['experimental_runs'] if abs(r['target_soc']-soc)<1e-9 and abs(r['target_h2_kg']-h2_target)<1e-9]
    if len(runs)!=1:raise ValueError('Missing target run')
    filename=f'soc_{soc:.3f}_h2_{h2_target:.3f}'.replace('.','p')+'_dispatch.csv'
    trace=pd.read_csv(io.BytesIO(files[filename]))
    prm,initial=build_case(plant);_,loads,pvs=load_case(profile=profile)
    states=reconstruct(trace,prm,initial,loads,pvs,offset);prior=states[decision_step]
    load=loads[decision_step:decision_step+2].tolist();pv=pvs[decision_step:decision_step+2].tolist()
    band=validate_targets(soc,h2_target,prm,runs[0]['soc_slack'],runs[0]['h2_slack_kg'])
    plan=optimize(prior,load,pv,prm,time_limit_s=time_limit,**band)
    act={k:plan.planned[0][k] for k in ACTION_KEYS}
    middle,ledger=step(prior,float(load[0]),float(pv[0]),act,prm)
    pred_h2=float(plan.planned[0]['planned_h2_kg']); pred_el=float(act['p_el_kw'])
    observed_h2=float(middle.h2.m_kg);observed_el=float(middle.el.p_prev)
    predicted_deficit=bus_deficit(act,float(load[0]),float(pv[0]),prm)
    requested_minus_executed_el=float(act['p_el_kw'])-float(ledger['p_el_kw'])
    rows=[]
    for alpha in ALPHAS:
        state=variant_state(middle,h2_kg=interpolate(observed_h2,pred_h2,alpha),el_prev_kw=interpolate(observed_el,pred_el,alpha))
        check=probe(state,float(load[1]),float(pv[1]),prm,band,time_limit)
        rows.append({'alpha_planned_fraction':alpha,'h2_kg':state.h2.m_kg,'el_prev_kw':state.el.p_prev,
                     'solver_status':check['solver_status'],'solver_message':check['solver_message'],
                     'diagnostic_counterfactual':alpha!=0})
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'joint_precision_sensitivity.csv',index=False)
    reconciliation=[
        {'variable':'electrolyser_power_kw','planned':pred_el,'executed':observed_el,'delta_executed_minus_planned':observed_el-pred_el},
        {'variable':'hydrogen_inventory_kg','planned':pred_h2,'executed':observed_h2,'delta_executed_minus_planned':observed_h2-pred_h2},
        {'variable':'battery_soc','planned':float(plan.planned[0]['planned_soc']),'executed':float(middle.battery.soc),'delta_executed_minus_planned':float(middle.battery.soc)-float(plan.planned[0]['planned_soc'])}]
    pd.DataFrame(reconciliation).to_csv(out/'command_state_reconciliation.csv',index=False)
    h2_delta_from_power=requested_minus_executed_el*prm.dt_h*prm.electrolyzer.eta/prm.hydrogen.lhv_kwh_per_kg
    verdict='COUPLED_NUMERICAL_STATE_SENSITIVITY' if rows[0]['solver_status']=='SOLVER_INFEASIBLE' and rows[-1]['solver_status']=='OPTIMAL' else 'NOT_REPRODUCED_OR_UNRESOLVED'
    summary={'status':'GATE3_CLOSURE_PHASE_H_CORRECTION_QUALIFICATION_DIAGNOSTIC',
      'source_sha256':hashlib.sha256(raw).hexdigest(),'trace_sha256':hashlib.sha256(files[filename]).hexdigest(),
      'decision_step':decision_step,'forecast_mode':'PERFECT_INFORMATION_OFFLINE_ONLY',
      'planned_bus_deficit_kw':predicted_deficit,'simulator_load_shedding_kw':float(ledger['p_unserved_kw']),
      'requested_minus_executed_el_kw':requested_minus_executed_el,
      'hydrogen_difference_kg':observed_h2-pred_h2,'hydrogen_difference_explained_by_el_reduction_kg':-h2_delta_from_power,
      'hydrogen_accounting_residual_kg':(observed_h2-pred_h2)+h2_delta_from_power,
      'scenarios':rows,'verdict':verdict,'controller_modified':False,'plant_modified':False,
      'hard_terminal_relaxed':False,'solver_tolerances_modified':False,
      'correction_authorised':False,'validated_fuel_savings_claim_admissible':False,
      'limitations':'One incident, seven coupled interpolation points, fixed solver settings. Diagnostic counterfactuals are not physically executed states. No global correction or multi-window validation.'}
    (out/'gate3_closure_phase_h_verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='scenarios'},indent=2))
    print(pd.DataFrame(rows)[['alpha_planned_fraction','solver_status']].to_string(index=False))
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/gate3_closure_phase_b'))
    p.add_argument('--plant',default='P4');p.add_argument('--profile',default='evening_peak')
    p.add_argument('--offset',type=int,default=2496);p.add_argument('--hours',type=int,default=24)
    p.add_argument('--horizon',type=int,default=12);p.add_argument('--decision-step',type=int,default=2518)
    p.add_argument('--soc',type=float,default=.5);p.add_argument('--h2-target',type=float,default=2.)
    p.add_argument('--time-limit',type=float,default=12.);p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_h'))
    audit(**vars(p.parse_args()))
if __name__=='__main__':main()
