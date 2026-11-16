"""Gate 3B: causal forecast supervisory replay with explicit solver/fallback audit.

Public-data synthetic load and gridded weather, NOT a field-validated forecast.
Optimisation uses the observed current-hour load/PV (nowcast) and past-only
same-hour-day-before estimates for future horizons; no future observations enter
solver input. Perfect foresight remains in separate G3A demonstrator.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from src.controllers.milp_deterministic import optimize
from src.experiments.gate3a_deterministic import build, load_monthly_sales, load_nsrdb_polar, reconstruct_hourly_sales, pv_tilted_kw
from src.sim.microgrid_simulator import step


def causal_forecast(actual:np.ndarray, step_index:int, horizon:int, *, nowcast:float|None=None)->np.ndarray:
    """Historical seasonal persistence. For lead >0 use only indices < step_index."""
    if step_index<0 or step_index>=len(actual) or horizon<1:raise ValueError('Invalid forecast indexing')
    out=np.empty(horizon,dtype=float)
    for h in range(horizon):
        if h==0:
            # Real-time input currently measured at dispatch boundary.
            out[h]=float(actual[step_index] if nowcast is None else nowcast)
        else:
            anchor=step_index+h-24
            if 0<=anchor<step_index:out[h]=float(actual[anchor])
            elif step_index>0:out[h]=float(np.mean(actual[max(0,step_index-24):step_index]))
            else:out[h]=float(actual[0])
    if not np.isfinite(out).all() or (out<0).any():raise ValueError('Invalid forecast')
    return out


def conservative_fallback(state,load_kw,pv_kw,prm):
    """No opportunistic electrolyser/charging; physical simulator enforces min commitments.
    Treat this as a bounded fallback policy, NOT guaranteed zero-shed control.
    """
    diff=max(0.,float(load_kw)-float(pv_kw))
    soc_avail=max(0.,(state.battery.soc-prm.battery.soc_min)*prm.battery.e_kwh*prm.battery.eta_dis/prm.dt_h)
    discharge=min(diff,prm.battery.p_kw,soc_avail)
    remaining=max(0.,diff-discharge)
    # Attempt diesel commitment; the independent simulator may lock startup.
    on=int(state.dg.u_on or (remaining>1e-7))
    dg=min(prm.diesel.p_kw_max,max(prm.diesel.p_kw_min if on else 0.,remaining)) if on else 0.
    return {'p_bat_dis_kw':discharge,'p_bat_ch_kw':0.,'p_fc_kw':0.,'u_fc':0,
            'p_el_kw':0.,'u_el':0,'p_dg_kw':dg,'u_dg':on}


def build_case(plant_id:str):
    if plant_id not in {'P2','P3','P4'}:raise ValueError('Plant must be P2, P3 or P4')
    cfg={'project':{'timestep_minutes':60},
      'battery':dict(e_kwh=800. if plant_id=='P3' else 400.,p_kw=120.,soc_min=.2,soc_max=.9,eta_ch=.95,eta_dis=.95,soc_init=.5),
      'hydrogen':dict(lhv_kwh_per_kg=33.33,tank_kg=100. if plant_id=='P4' else 0.,tank_init_kg=0.),
      'electrolyzer':dict(p_kw_max=80. if plant_id=='P4' else 0.,p_kw_min=10. if plant_id=='P4' else 0.,ramp_kw_per_step=20.,eta=.65,aux_alpha_kw_per_kgph=.5,aux_beta_kw=1.,start_penalty=.05,ramp_penalty=.002),
      'fuelcell':dict(p_kw_max=60. if plant_id=='P4' else 0.,p_kw_min=5. if plant_id=='P4' else 0.,ramp_kw_per_step=20.,eta=.55,start_penalty=.05,ramp_penalty=.002),
      'diesel':dict(p_kw_max=200.,p_kw_min=20.,min_up_steps=2,min_down_steps=2,fuel_phi0_lph=3.,fuel_phi1_lph_per_kw=.22)}
    return build(cfg)


def replay(*,steps:int=24,horizon:int=12,plant:str='P4',offset:int=3500,
           out:Path=Path('results/gate3b_predictive'),time_limit:float=12.,
           force_failure_step:int|None=None,mode:str='causal'):
    if steps<1 or horizon<1 or offset<24 or time_limit<=0:raise ValueError('Invalid replay controls')
    if mode not in ('causal','perfect'):raise ValueError('Mode must be causal or perfect')
    root=Path(__file__).resolve().parents[2]
    mon=load_monthly_sales(root/'data/external/public_monthly_sales.csv','Shageluk',2019)
    weather=load_nsrdb_polar(root/'data/external/shageluk_nsrdb_polar_2019.csv',2019)
    demand=(reconstruct_hourly_sales(mon,2019,'evening_peak')/.95).to_numpy(dtype=float)
    pv=pv_tilted_kw(weather,400.,60.).to_numpy(dtype=float)
    idx=weather.index
    if offset+steps>len(demand):raise ValueError('Requested window beyond data')
    prm,state=build_case(plant)
    rows=[];failures=0;max_discrepancy=0.;failed_reasons={};lead1_load=[];lead1_pv=[]
    for t in range(offset,offset+steps):
        n=min(horizon,len(demand)-t)
        if mode=='causal':
            fload=causal_forecast(demand,t,n);fpv=causal_forecast(pv,t,n)
        else:fload=demand[t:t+n].copy();fpv=pv[t:t+n].copy()
        if n>1:
            lead1_load.append(abs(fload[1]-demand[t+1]))
            lead1_pv.append(abs(fpv[1]-pv[t+1]))
        tic=time.perf_counter();sol=None;cause='';fallback=False;discrepancy=0.
        try:
            if force_failure_step is not None and (t-offset)==force_failure_step:
                raise RuntimeError('Injected solver failure for fallback test')
            # Soft terminal requirement: target INITIAL SOC for each local optimisation.
            # It is a *penalty*, not forced in the reliability stage.
            sol=optimize(state,fload,fpv,prm,time_limit_s=time_limit,
                 terminal_soc_target=.5,terminal_h2_target_kg=0. if plant=='P4' else None)
            next_state,ledger=step(state,float(demand[t]),float(pv[t]),sol.action,prm)
            predicted=sol.planned[0]
            discrepancy=max(abs(ledger['p_unserved_kw']-predicted['predicted_unserved_kw']),
              abs(ledger['soc']-predicted['planned_soc']),abs(ledger['h2_kg']-predicted['planned_h2_kg']),
              abs(ledger['p_dg_kw']-sol.action['p_dg_kw']),abs(ledger['p_el_kw']-sol.action['p_el_kw']),
              abs(ledger['p_fc_kw']-sol.action['p_fc_kw']))
            if discrepancy>1e-3 or abs(ledger['p_balance_error_kw'])>1e-6:
                raise ArithmeticError('Optimiser-to-plant verification mismatch')
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            # Never use a partial optimiser transition; replay from the original state.
            fallback=True;failures+=1;cause=f'{type(exc).__name__}: {exc}'
            failed_reasons[cause]=failed_reasons.get(cause,0)+1
            action=conservative_fallback(state,float(demand[t]),float(pv[t]),prm)
            next_state,ledger=step(state,float(demand[t]),float(pv[t]),action,prm)
        elapsed=time.perf_counter()-tic
        max_discrepancy=max(max_discrepancy,discrepancy if not fallback else 0.)
        rows.append({'timestamp_utc':str(idx[t]),'plant':plant,'forecast_mode':mode,
          'actual_load_kw':float(demand[t]),'actual_pv_kw':float(pv[t]),
          'next_hour_load_forecast_kw':float(fload[1]) if n>1 else np.nan,
          'next_hour_pv_forecast_kw':float(fpv[1]) if n>1 else np.nan,
          'solver_status':sol.status if sol is not None and not fallback else 'fallback',
          'primary_gap':sol.primary_mip_gap if sol is not None and not fallback else np.nan,
          'secondary_gap':sol.secondary_mip_gap if sol is not None and not fallback else np.nan,
          'solve_seconds':elapsed,'fallback':fallback,'fallback_reason':cause,
          'terminal_soc_shortfall_kwh':sol.terminal_soc_shortfall_kwh if sol and not fallback else np.nan,
          'first_step_discrepancy':discrepancy if not fallback else np.nan,**ledger})
        state=next_state
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'dispatch_replay.csv',index=False)
    stats={'plant':plant,'year':2019,'steps':steps,'horizon':horizon,'offset':offset,
      'forecast_mode':mode,'forecast_provenance':'observed current-hour nowcast; future hours past-only 24h seasonal persistence' if mode=='causal' else 'PERFECT FORESIGHT UPPER BOUND',
      'community_load_status':'reconstructed from 2019 utility sales; NOT measured hourly load',
      'solar_status':'NSRDB modelled resource with approximate tilted-array PV model',
      'diesel_status':'unvalidated generic fuel coefficients',
      'terminal_policy':'soft 50% SOC target in secondary objective after reliability optimisation; no hard terminal guarantee',
      'total_unserved_kwh':float(sum(r['p_unserved_kw']*prm.dt_h for r in rows)),
      'total_fuel_l':float(sum(r['diesel_fuel_l'] for r in rows)),
      'final_soc':float(state.battery.soc),'final_hydrogen_kg':float(state.h2.m_kg),
      'fallback_count':failures,'fallback_reasons':failed_reasons,
      'mean_absolute_lead1_load_error_kw':float(np.mean(lead1_load)) if lead1_load else None,
      'mean_absolute_lead1_pv_error_kw':float(np.mean(lead1_pv)) if lead1_pv else None,
      'max_first_step_discrepancy':max_discrepancy,
      'max_balance_residual_kw':max(abs(r['p_balance_error_kw']) for r in rows),
      'max_solver_seconds':max(r['solve_seconds'] for r in rows),
      'note':'Diagnostic predictive replay; NOT scientifically validated superiority or deployment guarantee'}
    (out/'verification.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    return stats


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=24);ap.add_argument('--horizon',type=int,default=12)
    ap.add_argument('--offset',type=int,default=3500);ap.add_argument('--plant',choices=['P2','P3','P4'],default='P4')
    ap.add_argument('--mode',choices=['causal','perfect'],default='causal');ap.add_argument('--time-limit',type=float,default=12.)
    ap.add_argument('--out',type=Path,default=Path('results/gate3b_predictive'))
    a=ap.parse_args();print(json.dumps(replay(steps=a.steps,horizon=a.horizon,plant=a.plant,offset=a.offset,out=a.out,time_limit=a.time_limit,mode=a.mode),indent=2))
if __name__=='__main__':main()
