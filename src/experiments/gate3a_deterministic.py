"""Gate 3A demonstrator: explicit perfect-foresight upper-bound forecasts (NOT deployable forecasts)."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from src.controllers.milp_deterministic import optimize
from src.experiments.common import build
from src.experiments.gate2_community_foundation import load_monthly_sales,load_nsrdb_polar,reconstruct_hourly_sales
from src.experiments.gate2c_adequacy import pv_tilted_kw
from src.sim.microgrid_simulator import step


def run(steps:int=24,horizon:int=12,plant_id:str='P4',out:Path=Path('results/gate3a_deterministic'),offset:int=3500,limit_s:float=12.):
    if steps<1 or horizon<1 or offset<0:raise ValueError('Invalid replay schedule')
    root=Path(__file__).resolve().parents[2]
    mon=load_monthly_sales(root/'data/external/public_monthly_sales.csv','Shageluk',2019)
    solar=load_nsrdb_polar(root/'data/external/shageluk_nsrdb_polar_2019.csv',2019)
    demand=reconstruct_hourly_sales(mon,2019,'evening_peak')/.95
    pv=pv_tilted_kw(solar,400.,60.)
    if not demand.index.equals(pv.index):raise ValueError('Demand and PV time indexes do not match')
    cfg={'project':{'timestep_minutes':60},
         'battery':dict(e_kwh=400.,p_kw=120.,soc_min=.2,soc_max=.9,eta_ch=.95,eta_dis=.95,soc_init=.5),
         'hydrogen':dict(lhv_kwh_per_kg=33.33,tank_kg=100.,tank_init_kg=0.),
         'electrolyzer':dict(p_kw_max=80.,p_kw_min=10.,ramp_kw_per_step=20.,eta=.65,aux_alpha_kw_per_kgph=.5,aux_beta_kw=1.,start_penalty=.05,ramp_penalty=.002),
         'fuelcell':dict(p_kw_max=60.,p_kw_min=5.,ramp_kw_per_step=20.,eta=.55,start_penalty=.05,ramp_penalty=.002),
         'diesel':dict(p_kw_max=200.,p_kw_min=20.,min_up_steps=2,min_down_steps=2,fuel_phi0_lph=3.,fuel_phi1_lph_per_kw=.22)}
    if plant_id not in {'P2','P3','P4'}:raise ValueError('Frozen primary plants only: P2, P3, P4')
    if plant_id=='P2':cfg['hydrogen']['tank_kg']=0.;cfg['electrolyzer']['p_kw_max']=0.;cfg['electrolyzer']['p_kw_min']=0.;cfg['fuelcell']['p_kw_max']=0.;cfg['fuelcell']['p_kw_min']=0.
    if plant_id=='P3':
        cfg['battery']['e_kwh']=800.
        cfg['hydrogen']['tank_kg']=0.;cfg['electrolyzer']['p_kw_max']=0.;cfg['electrolyzer']['p_kw_min']=0.;cfg['fuelcell']['p_kw_max']=0.;cfg['fuelcell']['p_kw_min']=0.
    prm,state=build(cfg)
    if offset+steps>len(demand):raise ValueError('Requested replay window exceeds annual data')
    rows=[]
    for i in range(offset,offset+steps):
        look=min(horizon,len(demand)-i)
        tic=time.perf_counter()
        sol=optimize(state,demand.iloc[i:i+look].to_numpy(),pv.iloc[i:i+look].to_numpy(),prm,time_limit_s=limit_s)
        elapsed=time.perf_counter()-tic
        nxt,ledger=step(state,float(demand.iloc[i]),float(pv.iloc[i]),sol.action,prm)
        # Solver and simulator expected to agree on executed first-step quantities.
        predicted=sol.planned[0]
        mismatches={
            'unserved_kw':abs(ledger['p_unserved_kw']-predicted['predicted_unserved_kw']),
            'soc':abs(ledger['soc']-predicted['planned_soc']),
            'h2_kg':abs(ledger['h2_kg']-predicted['planned_h2_kg']),
            'diesel_kw':abs(ledger['p_dg_kw']-sol.action['p_dg_kw']),
            'fc_kw':abs(ledger['p_fc_kw']-sol.action['p_fc_kw']),
            'el_kw':abs(ledger['p_el_kw']-sol.action['p_el_kw']),
        }
        if max(mismatches.values())>1e-3:
            raise ArithmeticError(f'MILP/independent simulator first-step mismatch at {i}: {mismatches}')
        rows.append({'timestamp_utc':str(demand.index[i]),'plant_id':plant_id,'solve_seconds':elapsed,
                     'planned_horizon_unserved_kwh':sol.primary_unserved_kwh,
                     'planned_horizon_fuel_l':sol.secondary_fuel_l,**ledger})
        state=nxt
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'dispatch_replay.csv',index=False)
    stats={'plant_id':plant_id,'year':2019,'steps':steps,'horizon_steps':horizon,'offset':offset,
           'forecast_assumption':'PERFECT FORESIGHT for solver verification ONLY; not a field-achievable MPC claim',
           'load_status':'reconstructed customer sales with assumed 5% loss uplift',
           'pv_status':'modelled tilted NSRDB resource',
           'diesel_fuel_status':'assumed generic coefficients; NOT calibrated to Shageluk',
           'initial_hydrogen_kg':0.,'total_unserved_kwh':sum(r['p_unserved_kw'] for r in rows),
           'total_fuel_l':sum(r['diesel_fuel_l'] for r in rows),
           'maximum_balance_residual_kw':max(abs(r['p_balance_error_kw']) for r in rows),
           'maximum_solve_seconds':max(r['solve_seconds'] for r in rows),
           'max_first_step_feasibility_discrepancy':'<1e-3 (checked every executed step)'}
    (out/'verification.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    return stats


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=24);ap.add_argument('--horizon',type=int,default=12)
    ap.add_argument('--offset',type=int,default=3500);ap.add_argument('--plant',choices=['P2','P3','P4'],default='P4')
    ap.add_argument('--time-limit',type=float,default=12.);ap.add_argument('--out',type=Path,default=Path('results/gate3a_deterministic'))
    a=ap.parse_args();print(json.dumps(run(a.steps,a.horizon,a.plant,a.out,a.offset,a.time_limit),indent=2))
if __name__=='__main__':main()
