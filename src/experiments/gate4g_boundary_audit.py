"""Read-only Gate 4G forensic replay of the first unresolved Gate 4F stop.

Runs the frozen Gate 4F case; observes both real and forecast-reference plant
steps without changing the solver, controller, equipment physics or thresholds.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from src.experiments import gate4f_forecast_consistency as g4f
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3_closure_phase_k import stress_trajectories

OFFSET=1200
TARGET=1223
STRESS='load_plus_5pct'
POLICIES=('fixed_2kg','adaptive_release')


def measure_pair(real, forecast):
    """Return actual vs forecast-reference state deltas and raw ledger fields."""
    rs, rl, ra=real
    fs, fl, fa=forecast
    if ra['action'] != fa['action']:
        raise AssertionError('Actions differ between real and forecast replay')
    planned=ra['planned']
    soc_dev=float(fs.battery.soc-planned['planned_soc'])
    h2_dev=float(fs.h2.m_kg-planned['planned_h2_kg'])
    row={
        'step_index':int(ra['step_index']),
        'actual_load_kw':float(ra['load_kw']),
        'forecast_load_kw':float(fa['load_kw']),
        'actual_pv_kw':float(ra['pv_kw']),
        'forecast_pv_kw':float(fa['pv_kw']),
        'forecast_net_error_kw':float(ra['load_kw']-ra['pv_kw']-fa['load_kw']+fa['pv_kw']),
        'prior_soc':float(ra['prior_soc']), 'prior_h2_kg':float(ra['prior_h2_kg']),
        'planned_soc':float(planned['planned_soc']), 'planned_h2_kg':float(planned['planned_h2_kg']),
        'forecast_soc':float(fs.battery.soc),'forecast_h2_kg':float(fs.h2.m_kg),
        'actual_soc':float(rs.battery.soc),'actual_h2_kg':float(rs.h2.m_kg),
        'forecast_soc_residual':soc_dev,'forecast_h2_residual_kg':h2_dev,
        'forecast_reference_mismatch':max(abs(soc_dev),abs(h2_dev)),
        'forecast_induced_soc_delta':float(rs.battery.soc-fs.battery.soc),
        'forecast_induced_h2_delta_kg':float(rs.h2.m_kg-fs.h2.m_kg),
        'actual_balance_error_kw':float(rl['p_balance_error_kw']),
        'forecast_balance_error_kw':float(fl['p_balance_error_kw']),
        'requested_el_kw':float(ra['action'].get('p_el_kw',0)),
        'requested_fc_kw':float(ra['action'].get('p_fc_kw',0)),
        'requested_bat_charge_kw':float(ra['action'].get('p_bat_ch_kw',0)),
        'requested_bat_discharge_kw':float(ra['action'].get('p_bat_dis_kw',0)),
    }
    for key in ('p_el_kw','p_fc_kw','p_bat_ch_kw','p_bat_dis_kw','p_dg_kw','p_unserved_kw','p_comp_kw'):
        row['actual_'+key]=float(rl.get(key,0.))
        row['forecast_'+key]=float(fl.get(key,0.))
    row['exceeds_frozen_guard']=row['forecast_reference_mismatch']>1e-3
    return row


def audit(*,out=Path('results/gate4g_boundary_audit'),time_limit=12.):
    prm,_=build_case('P4')
    _,loads,pvs=load_case(profile='evening_peak')
    actual_l,actual_p=stress_trajectories(loads,pvs,1.05,1.)
    original=g4f.step
    observations=[];outcomes=[]
    for policy in POLICIES:
        calls=[]
        plans.clear()
        original_opt=g4f.optimize_executable
        original_adaptive=g4f.optimize_adaptive_executable
        steps_planned=[0]
        def capture_opt(*args,**kwargs):
            result=original_opt(*args,**kwargs)
            plans[(policy,OFFSET+steps_planned[0])]=dict(result[0].planned[0])
            steps_planned[0]+=1
            return result
        def capture_adaptive(*args,**kwargs):
            result=original_adaptive(*args,**kwargs)
            plans[(policy,OFFSET+steps_planned[0])]=dict(result[0].planned[0])
            steps_planned[0]+=1
            return result
        g4f.optimize_executable=capture_opt
        g4f.optimize_adaptive_executable=capture_adaptive
        def capture(state,load,pv,action,params):
            next_state,ledger=original(state,load,pv,action,params)
            calls.append((next_state,ledger,dict(action= dict(action),load_kw=float(load),pv_kw=float(pv),prior_soc=float(state.battery.soc),prior_h2_kg=float(state.h2.m_kg))))
            return next_state,ledger
        g4f.step=capture
        try:
            result,_=g4f.run_case(prm,actual_l,actual_p,OFFSET,policy,time_limit,
                                  forecast_loads=loads,forecast_pvs=pvs)
        finally:
            g4f.step=original
            g4f.optimize_executable=original_opt
            g4f.optimize_adaptive_executable=original_adaptive
        outcomes.append(dict(policy=policy,status=result['status'],completed_steps=result['completed_steps'],failure=result['failure']))
        # Every attempted hour must invoke actual and forecast-reference simulator once.
        if len(calls)%2:
            raise AssertionError('Unpaired simulator invocation')
        for index in range(0,len(calls),2):
            step_index=OFFSET+index//2
            real,forecast=calls[index:index+2]
            real[2]['step_index']=forecast[2]['step_index']=step_index
            planned=plans.get((policy,step_index))
            if planned is None:
                raise AssertionError(f'Missing solver prediction for {policy}/{step_index}')
            real[2]['planned']=forecast[2]['planned']=planned
            observations.append(dict(policy=policy,**measure_pair(real,forecast)))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if not observations: raise AssertionError('No boundary observations recorded')
    with (out/'gate4g_boundary_transitions.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(observations[0]));writer.writeheader();writer.writerows(observations)
    report={'status':'GATE4G_READ_ONLY_FIRST_REMAINING_STOP_AUDIT','case_count':len(outcomes),
            'target_step':TARGET,'cases':outcomes,'boundary_rows':len(observations),
            'target_step_captured_by_policy':{p:any(r['policy']==p and r['step_index']==TARGET for r in observations) for p in POLICIES},
            'failed_boundary_rows':[{'policy':r['policy'],'step_index':r['step_index'],
             'forecast_reference_mismatch':r['forecast_reference_mismatch'],
             'forecast_soc_residual':r['forecast_soc_residual'],
             'forecast_h2_residual_kg':r['forecast_h2_residual_kg']}
             for r in observations if r['exceeds_frozen_guard']],
            'controller_modified':False,'plant_modified':False,'solver_tolerances_modified':False,
            'reserve_formula_modified':False,'gate4_closed':False,
            'limitation':'Read-only capture of existing Gate4F execution, no correction or wider campaign.'}
    (out/'gate4g_verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2));return report

plans={}

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('results/gate4g_boundary_audit'));p.add_argument('--time-limit',type=float,default=12.)
    audit(**vars(p.parse_args()))

if __name__=='__main__':main()
