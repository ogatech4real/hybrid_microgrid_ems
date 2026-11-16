"""Gate 4H: two-case shadow feasibility check only; no full-campaign rerun."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from src.experiments.gate4h_el_executability import run_case
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3_closure_phase_k import stress_trajectories


def audit(*, out=Path('results/gate4h_targeted_check'),time_limit=12.):
    prm,_=build_case('P4')
    _,reference_load,reference_pv=load_case(profile='evening_peak')
    actual_load,actual_pv=stress_trajectories(reference_load,reference_pv,1.05,1.)
    cases=[]
    for policy in ('fixed_2kg','adaptive_release'):
        result,_=run_case(prm,actual_load,actual_pv,1200,policy,time_limit,
                          forecast_loads=reference_load,forecast_pvs=reference_pv)
        cases.append({'stress':'load_plus_5pct',**result})
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    path=out/'gate4h_targeted_cases.csv'
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(cases[0]));writer.writeheader();writer.writerows(cases)
    report={'status':'GATE4H_SHADOW_EL_FIRST_HOUR_REOPTIMIZATION_CHECK',
            'case_count':len(cases),'case_results':[{k:r[k] for k in ('policy','status','completed_steps','failure','strict_pass','engineering_unserved_kwh','el_clipping_kwh')} for r in cases],
            'both_strict_pass':all(r['strict_pass'] for r in cases),
            'production_controller_modified':False,'physical_simulator_modified':False,
            'solver_tolerances_modified':False,'reserve_formula_modified':False,
            'gate3_closed':True,'gate4_closed':False,
            'caveat':'A rejected/infeasible reoptimization is an experimental negative result, not a correction success. No full 36-case replay.'}
    (out/'gate4h_verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2));return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('results/gate4h_targeted_check'));p.add_argument('--time-limit',type=float,default=12.)
    audit(**vars(p.parse_args()))

if __name__=='__main__':main()
