"""Gate 3G-B retrospective joint endpoint feasibility screen.

This is an oracle diagnostic, NOT a controller, causal policy or fuel comparison.
Actual PV/load over the horizon is supplied to the unchanged finite-horizon MILP.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from src.controllers.milp_deterministic import optimize
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case


def validate_targets(soc, h2_kg, prm, soc_slack, h2_slack):
    if not (prm.battery.soc_min <= soc <= prm.battery.soc_max):
        raise ValueError('Battery target outside physical bounds')
    if not (0 <= h2_kg <= prm.hydrogen.tank_kg):
        raise ValueError('Hydrogen target outside physical bounds')
    if not (0 <= soc_slack <= 0.05 and 0 <= h2_slack <= 1.0):
        raise ValueError('Invalid target-band slack')
    return {'hard_terminal_soc_floor':max(prm.battery.soc_min,soc-soc_slack),
            'hard_terminal_soc_ceiling':min(prm.battery.soc_max,soc+soc_slack),
            'hard_terminal_h2_floor_kg':max(0.,h2_kg-h2_slack),
            'hard_terminal_h2_ceiling_kg':min(prm.hydrogen.tank_kg,h2_kg+h2_slack)}


def classify(message):
    s=message.lower()
    if 'infeasible' in s: return 'SOLVER_INFEASIBLE'
    if 'time limit' in s: return 'NOT_CERTIFIED_TIME_LIMIT'
    return 'NOT_CERTIFIED_OTHER'


def assess(state, prm, loads, pvs, soc, h2_kg, *, soc_slack=.005,
           h2_slack=.25, time_limit=12.):
    band=validate_targets(soc,h2_kg,prm,soc_slack,h2_slack)
    if time_limit<=0: raise ValueError('time_limit must be positive')
    row={'target_soc':float(soc),'target_h2_kg':float(h2_kg),
         'battery_lower_kwh':band['hard_terminal_soc_floor']*prm.battery.e_kwh,
         'battery_upper_kwh':band['hard_terminal_soc_ceiling']*prm.battery.e_kwh,
         'h2_lower_kg':band['hard_terminal_h2_floor_kg'],
         'h2_upper_kg':band['hard_terminal_h2_ceiling_kg'],
         'status':'NOT_EVALUATED','solver_certified':False,
         'zero_shed_certified':False,'planned_unserved_kwh':None,
         'planned_soc':None,'planned_h2_kg':None,'solver_message':None}
    try:
        sol=optimize(state,loads,pvs,prm,time_limit_s=time_limit,**band)
    except (RuntimeError,ValueError) as ex:
        row['status']=classify(str(ex));row['solver_message']=str(ex)
        return row
    row.update(status='OPTIMAL_WITH_SHEDDING' if sol.primary_unserved_kwh>0.001 else 'OPTIMAL_ZERO_SHED',
               solver_certified=True,zero_shed_certified=bool(sol.primary_unserved_kwh<=0.001),
               planned_unserved_kwh=float(sol.primary_unserved_kwh),
               planned_soc=float(sol.planned[-1]['planned_soc']),
               planned_h2_kg=float(sol.planned[-1]['planned_h2_kg']),
               solver_message=sol.primary_message)
    return row


def run(*,plant='P4',profile='evening_peak',offset=2496,hours=12,
        soc_targets=None,h2_targets=None,soc_slack=.005,h2_slack=.25,
        time_limit=12.,out=Path('results/gate3gb_joint_feasibility')):
    if hours<1 or offset<24 or offset+hours>8760:
        raise ValueError('Invalid window (24 prior hours required)')
    prm,state=build_case(plant)
    _,load,pv=load_case(profile=profile)
    soc_targets=([.40,.50,.60] if soc_targets is None else soc_targets)
    h2_targets=([0.,2.,5.] if h2_targets is None else h2_targets)
    if not soc_targets or not h2_targets:
        raise ValueError('Target grids cannot be empty')
    # Validate entire target grid before running expensive MILPs.
    for soc in soc_targets:
        for h2 in h2_targets:validate_targets(soc,h2,prm,soc_slack,h2_slack)
    loads=load[offset:offset+hours].tolist()
    pvs=pv[offset:offset+hours].tolist()
    rows=[assess(state,prm,loads,pvs,soc,h2,soc_slack=soc_slack,
                 h2_slack=h2_slack,time_limit=time_limit)
          for soc in soc_targets for h2 in h2_targets]
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'joint_target_screen.csv',index=False)
    report={'status':'GATE3GB_RETROSPECTIVE_ORACLE_SCREEN_ONLY','plant':plant,
            'profile':profile,'offset':offset,'hours':hours,
            'information_policy':'REALIZED future inputs (oracle); never used by live dispatch',
            'initial_soc':float(state.battery.soc),'initial_h2_kg':float(state.h2.m_kg),
            'soc_slack':soc_slack,'hydrogen_slack_kg':h2_slack,
            'total_targets':len(rows),'optimal_zero_shed':sum(r['zero_shed_certified'] for r in rows),
            'optimal_with_shedding':sum(r['status']=='OPTIMAL_WITH_SHEDDING' for r in rows),
            'solver_infeasible':sum(r['status']=='SOLVER_INFEASIBLE' for r in rows),
            'not_certified':sum(r['status'].startswith('NOT_CERTIFIED') for r in rows),
            'fuel_savings_claim_admissible':False,
            'limitation':'Single finite-horizon model reachability with realised future data; does not demonstrate reachability under causal forecasts or all three controllers. No physical validation.',
            'targets':rows}
    (out/'joint_feasibility.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plant',choices=('P3','P4'),default='P4')
    p.add_argument('--profile',choices=('flat','evening_peak','dual_peak'),default='evening_peak')
    p.add_argument('--offset',type=int,default=2496)
    p.add_argument('--hours',type=int,default=12)
    p.add_argument('--soc-targets',type=float,nargs='+')
    p.add_argument('--h2-targets',type=float,nargs='+')
    p.add_argument('--soc-slack',type=float,default=.005)
    p.add_argument('--h2-slack',type=float,default=.25)
    p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--out',type=Path,default=Path('results/gate3gb_joint_feasibility'))
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
if __name__=='__main__':main()
