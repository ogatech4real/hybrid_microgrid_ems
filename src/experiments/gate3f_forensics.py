"""Forensic reconstruction of an archived dispatch; never used to choose controls.

Replays documented REQUESTED controller outputs through the independent plant,
then tests constraint subsets on the same pre-decision state. Solver success or
failure describes only the mathematical model and solver, not physical proof.
"""
from __future__ import annotations
import argparse, json, zipfile
from dataclasses import asdict
from pathlib import Path
import pandas as pd
from src.experiments.gate3b_predictive import build_case,causal_forecast
from src.experiments.gate3c_comparison import load_case
from src.controllers.milp_deterministic import optimize
from src.sim.microgrid_simulator import step

ACTION_KEYS={'p_bat_ch_kw':'p_bat_ch_requested_kw',
 'p_bat_dis_kw':'p_bat_dis_requested_kw','p_el_kw':'p_el_requested_kw',
 'p_fc_kw':'p_fc_requested_kw','p_dg_kw':'p_dg_requested_kw'}

def reconstruct(rows,plant='P4',*,max_soc_error=2e-5):
    prm,state=build_case(plant)
    for i,r in enumerate(rows):
        action={k:float(r[v]) for k,v in ACTION_KEYS.items()}
        action.update({k:int(float(r[k])) for k in ('u_el','u_fc','u_dg')})
        nxt,ledger=step(state,float(r['load_kw']),float(r['pv_kw']),action,prm)
        if abs(ledger['soc']-float(r['soc']))>max_soc_error or abs(ledger['h2_kg']-float(r['h2_kg']))>1e-5:
            raise ValueError(f'Archive replay divergence at row {i} (SOC or H2)')
        if abs(ledger['p_balance_error_kw'])>1e-6:
            raise ValueError(f'Archive power balance divergence at row {i}')
        state=nxt
    return prm,state

def run(*,input_zip=None,input_csv=None,output=Path('results/gate3f_april_forensics'),plant='P4',
        member='gate3e_seasonal_72h/spring_april/evening_peak/dispatch_all.csv',
        horizon=12,time_limit=12.):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if input_zip is not None and input_csv is not None:
        raise ValueError('Specify only one input source')
    if input_zip is not None:
        with zipfile.ZipFile(input_zip) as archive:
            # Explicit member path prevents unsafe extraction and ambiguity.
            df=pd.read_csv(archive.open(member))
    else:
        trace=Path(input_csv) if input_csv is not None else Path(__file__).resolve().parents[2]/'data/verification/gate3e_april_milp_trace.csv'
        df=pd.read_csv(trace)
    df=df.loc[df.controller=='milp_causal'].reset_index(drop=True)
    if len(df)<2 or not bool(df.hard_terminal_relaxed.iloc[-1]):
        raise ValueError('Archive does not contain expected final-hour relaxed MILP trace')
    if df.step_index.diff().iloc[1:].ne(1).any():
        raise ValueError('Noncontiguous archive dispatch')
    prm,state=reconstruct(df.iloc[:-1].to_dict('records'),plant)
    last=df.iloc[-1]
    # Dispatch input is current-hour real observation; past values only for future
    # forecasts. The retrospective actual-nowcast checks are NOT controlling actions.
    _,loads,pvs=load_case(profile=str(last.profile),loss_fraction=float(last.loss_fraction))
    t=int(last.step_index)
    forecast_load=causal_forecast(loads,t,1)
    forecast_pv=causal_forecast(pvs,t,1)
    if abs(forecast_load[0]-last.load_kw)>1e-6 or abs(forecast_pv[0]-last.pv_kw)>1e-6:
        raise ValueError('Archive values do not agree with frozen reconstruction')
    floor=0.5-0.005;ceil=0.5+0.01
    trials={
      'full_joint_band':dict(hard_terminal_soc_floor=floor,hard_terminal_soc_ceiling=ceil,hard_terminal_h2_floor_kg=0.,hard_terminal_h2_ceiling_kg=1.),
      'soc_floor_only':dict(hard_terminal_soc_floor=floor),
      'soc_ceiling_only':dict(hard_terminal_soc_ceiling=ceil),
      'hydrogen_band_only':dict(hard_terminal_h2_floor_kg=0.,hard_terminal_h2_ceiling_kg=1.),
      'no_terminal_bounds':dict(),
    }
    results=[]
    for name,kw in trials.items():
        try:
            sol=optimize(state,forecast_load,forecast_pv,prm,time_limit_s=time_limit,**kw)
            results.append({'trial':name,'success':True,'status':sol.status,'failure':None})
        except (RuntimeError,ValueError) as ex:
            results.append({'trial':name,'success':False,'status':'not_certified_optimal','failure':str(ex)})
    # Necessary but not sufficient reachability bound: one-hour maximal battery
    # intake when DG, PV and battery converter are unconstrained by commitment.
    energy_gap_kwh=max(0.,floor-state.battery.soc)*prm.battery.e_kwh
    max_intake_kwh=min(prm.battery.p_kw,prm.diesel.p_kw_max+float(last.pv_kw))*prm.dt_h*prm.battery.eta_ch
    report={'status':'RETROSPECTIVE_DIAGNOSTIC_ONLY','plant':plant,'step_index':t,
      'timestamp_utc':str(last.timestamp_utc), 'reconstructed_pre_step_state':asdict(state),
      'battery_soc_at_decision':float(state.battery.soc),'battery_target_floor_soc':floor,
      'required_battery_energy_gain_kwh':energy_gap_kwh,
      'optimistic_max_battery_gain_kwh':max_intake_kwh,
      'simple_power_bound_proves_unreachable':bool(energy_gap_kwh>max_intake_kwh+1e-8),
      'isolated_solver_trials':results,
      'note':'All trials are after-the-fact; no dispatch altered. Solver infeasibility is not physical infeasibility.'}
    (output/'april_diagnosis.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    pd.DataFrame(results).to_csv(output/'constraint_ablation.csv',index=False)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input-zip',type=Path)
    p.add_argument('--input-csv',type=Path)
    p.add_argument('--output',type=Path,default=Path('results/gate3f_april_forensics'))
    p.add_argument('--plant',choices=('P3','P4'),default='P4')
    p.add_argument('--member',default='gate3e_seasonal_72h/spring_april/evening_peak/dispatch_all.csv')
    p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--time-limit',type=float,default=12.)
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
if __name__=='__main__':main()
