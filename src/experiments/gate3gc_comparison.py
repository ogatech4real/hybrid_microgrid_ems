"""Gate 3G-C: unchanged-controller causal replay and retrospective endpoint screening.

The Gate 3G-B oracle certifies reachability by ONE finite-horizon MILP; it does
NOT enforce terminal targets on the three causal controllers. This module
reports realised target compliance, quality and reliability without correcting
inventories or representing diagnostic fuel differences as validated savings.
"""
from __future__ import annotations
import argparse
import json
from itertools import combinations
from pathlib import Path
import math
import pandas as pd
from src.experiments.gate3c_comparison import compare, CONTROLLERS
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3gb_feasibility import validate_targets


def target_band(prm, soc, h2, soc_slack=.005, h2_slack=.25):
    limits = validate_targets(soc, h2, prm, soc_slack, h2_slack)
    return dict(target_soc=float(soc), target_h2_kg=float(h2),
                battery_lower_kwh=limits['hard_terminal_soc_floor'] * prm.battery.e_kwh,
                battery_upper_kwh=limits['hard_terminal_soc_ceiling'] * prm.battery.e_kwh,
                h2_lower_kg=limits['hard_terminal_h2_floor_kg'],
                h2_upper_kg=limits['hard_terminal_h2_ceiling_kg'])


def evaluate_endpoint(summary, target, *, eps=1e-7):
    b = float(summary['final_battery_soc']) * float(summary['battery_capacity_kwh'])
    h = float(summary['final_hydrogen_kg'])
    if not (math.isfinite(b) and math.isfinite(h)):
        raise ValueError('Nonfinite terminal inventories')
    b_ok = target['battery_lower_kwh']-eps <= b <= target['battery_upper_kwh']+eps
    h_ok = target['h2_lower_kg']-eps <= h <= target['h2_upper_kg']+eps
    return {'controller':summary['controller'], **target,
            'realised_battery_kwh':b, 'realised_h2_kg':h,
            'battery_in_band':bool(b_ok),'hydrogen_in_band':bool(h_ok),
            'joint_target_met':bool(b_ok and h_ok),
            'battery_shortfall_to_band_kwh':max(0.,target['battery_lower_kwh']-b),
            'battery_excess_above_band_kwh':max(0.,b-target['battery_upper_kwh']),
            'hydrogen_shortfall_to_band_kg':max(0.,target['h2_lower_kg']-h),
            'hydrogen_excess_above_band_kg':max(0.,h-target['h2_upper_kg']),
            'engineering_unserved_kwh':float(summary['engineering_unserved_kwh']),
            'fallback_count':int(summary['fallback_count']),
            'hard_terminal_relaxations':int(summary['hard_terminal_relaxations']),
            'generic_fuel_l_DIAGNOSTIC_ONLY':float(summary['fuel_l_generic_NOT_VALIDATED'])}


def screen_pairs(rows, *, reliability_tol_kwh=.001, inventory_tol_kwh=4., h2_tol_kg=.25):
    if min(reliability_tol_kwh,inventory_tol_kwh,h2_tol_kg)<0:
        raise ValueError('Negative tolerance')
    results=[]
    for a,b in combinations(rows,2):
        if a['target_soc'] != b['target_soc'] or a['target_h2_kg'] != b['target_h2_kg']:
            raise ValueError('Mismatched targets in pair')
        db=abs(a['realised_battery_kwh']-b['realised_battery_kwh'])
        dh=abs(a['realised_h2_kg']-b['realised_h2_kg'])
        reliability=abs(a['engineering_unserved_kwh']-b['engineering_unserved_kwh']) <= reliability_tol_kwh
        quality=all(x['fallback_count']==0 and x['hard_terminal_relaxations']==0 for x in (a,b))
        joint=bool(a['joint_target_met'] and b['joint_target_met'] and db<=inventory_tol_kwh and dh<=h2_tol_kg)
        eligible=bool(joint and reliability and quality)
        results.append({'controller_a':a['controller'],'controller_b':b['controller'],
            'target_soc':a['target_soc'],'target_h2_kg':a['target_h2_kg'],
            'endpoint_battery_difference_kwh':db,'endpoint_h2_difference_kg':dh,
            'joint_target_and_pairwise_inventory_matched':joint,
            'reliability_matched':bool(reliability),'quality_pass_both':bool(quality),
            'generic_comparison_screen_pass':eligible,
            'validated_fuel_savings_claim_admissible':False,
            'fuel_difference_l_DIAGNOSTIC_ONLY':a['generic_fuel_l_DIAGNOSTIC_ONLY']-b['generic_fuel_l_DIAGNOSTIC_ONLY']})
    return results


def run(*, plant='P4', profile='evening_peak', offset=2496, hours=12, horizon=12,
        soc_targets=(.5,), h2_targets=(0.,2.),soc_slack=.005,h2_slack=.25,
        controllers=CONTROLLERS, time_limit=12.,out=Path('results/gate3gc_replay')):
    if plant!='P4': raise ValueError('Gate 3G-C joint H2 comparison requires P4')
    if hours<1 or horizon<1 or offset<24 or offset+hours>8760 or time_limit<=0:
        raise ValueError('Invalid replay window')
    if not controllers or len(set(controllers))!=len(controllers) or set(controllers)-set(CONTROLLERS):
        raise ValueError('Invalid controller selection')
    if not soc_targets or not h2_targets: raise ValueError('Empty target grid')
    prm,_=build_case(plant)
    bands=[target_band(prm,s,h,soc_slack,h2_slack) for s in soc_targets for h in h2_targets]
    out=Path(out)
    # Causal replay is performed ONCE: different target bands are a post-run screen,
    # NOT separately influenced dispatch policies.
    report=compare(plant=plant,profile=profile,offset=offset,steps=hours,horizon=horizon,
        controllers=tuple(controllers),time_limit=time_limit,terminal_policy='diagnostic',out=out/'unchanged_controller_replay')
    summaries=[]
    for s in report['results']:
        summaries.append({**s,'battery_capacity_kwh':float(prm.battery.e_kwh)})
    screened=[evaluate_endpoint(s,b) for b in bands for s in summaries]
    paired=[]
    for i in range(0,len(screened),len(summaries)):
        paired.extend(screen_pairs(screened[i:i+len(summaries)]))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(screened).to_csv(out/'realised_terminal_screen.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'pairwise_target_screen.csv',index=False)
    compact={'status':'GATE3GC_UNCHANGED_CAUSAL_REPLAY_SCREEN_ONLY','plant':plant,'profile':profile,
        'offset':offset,'hours':hours,'horizon':horizon,'controllers':list(controllers),
        'dispatch_target_enforcement':'NONE; baseline controllers unchanged; retrospective screening only',
        'causal_dispatch':True,'oracle_target_reachability_not_controller_reachability':True,
        'targets_evaluated':len(bands),'endpoint_screen_rows':len(screened),
        'pairs_screened':len(paired),'generic_pairs_passing_screen':sum(p['generic_comparison_screen_pass'] for p in paired),
        'validated_fuel_savings_claim_admissible':False,
        'reason':'Synthetic inputs and generic diesel coefficients not validated; endpoint matching is screening, not experimental validation',
        'realised_targets':screened,'pairwise':paired}
    (out/'gate3gc_verification.json').write_text(json.dumps(compact,indent=2),encoding='utf-8')
    return compact


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plant',choices=['P4'],default='P4')
    p.add_argument('--profile',choices=['flat','evening_peak','dual_peak'],default='evening_peak')
    p.add_argument('--offset',type=int,default=2496)
    p.add_argument('--hours',type=int,default=12)
    p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--soc-targets',nargs='+',type=float,default=[.5])
    p.add_argument('--h2-targets',nargs='+',type=float,default=[0.,2.])
    p.add_argument('--soc-slack',type=float,default=.005)
    p.add_argument('--h2-slack',type=float,default=.25)
    p.add_argument('--controllers',nargs='+',choices=CONTROLLERS,default=list(CONTROLLERS))
    p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--out',type=Path,default=Path('results/gate3gc_replay'))
    result=run(**vars(p.parse_args()))
    print(json.dumps({k:v for k,v in result.items() if k not in ('realised_targets','pairwise')},indent=2))

if __name__=='__main__':main()
