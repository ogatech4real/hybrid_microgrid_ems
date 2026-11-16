"""Phase T opt-in adapter comparison against frozen Phase R evidence; no production edits."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from unittest.mock import patch
from src.controllers import milp_deterministic as controller
from src.controllers.gate3_executable_dispatch import optimize_executable
from src.experiments import gate3_closure_phase_o as phase_o
from src.experiments.gate3_closure_phase_j import assessed_success
from src.experiments.gate3_closure_phase_k import STRESSES,stress_trajectories
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets

KNOWN=(('load_plus_5pct',5200,0.),('load_plus_5pct',5200,2.),
       ('load_plus_5pct',1200,0.),('pv_minus_5pct',1200,0.))

def audit(source=Path('results/gate3_closure_phase_r'), out=Path('results/gate3_closure_phase_t'),time_limit=12.):
    source=Path(source);out=Path(out)
    raw=list(csv.DictReader((source/'certified_cases.csv').open(newline='',encoding='utf-8-sig')))
    expected={(r['stress'],int(r['offset']),float(r['target_h2_kg'])):r for r in raw if r['policy']=='shadow_fc_el_certified'}
    if len(expected)!=32 or not all(k in expected for k in KNOWN):raise ValueError('Full frozen Phase R shadow matrix required')
    prm,_=build_case('P4');_,loads,pvs=load_case(profile='evening_peak')
    rows=[]
    for stress,offset,target in KNOWN:
        load_scale,pv_scale=STRESSES[stress]
        sl,sp=stress_trajectories(loads,pvs,load_scale,pv_scale)
        band=validate_targets(.5,target,prm,.005,.25)
        certs=[]
        original_optimize=controller.optimize
        def adapter(*a,**kw):
            solution,certificate=optimize_executable(*a,_optimizer=original_optimize,**kw)
            certs.append(certificate)
            return solution
        with patch.object(controller,'optimize',adapter):
            result,trace=phase_o.run_case(prm,sl,sp,offset,24,12,band,time_limit,False)
        result['strict_pass']=bool(assessed_success(result))
        frozen=expected[(stress,offset,target)]
        reproducible=(result['strict_pass'] == (frozen['strict_pass']=='True') and
            result['status']==frozen['status'] and
            abs(float(result['engineering_unserved_kwh'])-float(frozen['engineering_unserved_kwh']))<1e-7 and
            abs(float(result['el_clipping_kwh'])-float(frozen['el_clipping_kwh']))<1e-7 and
            abs(float(result['terminal_soc'])-float(frozen['terminal_soc']))<1e-7 and
            abs(float(result['terminal_h2_kg'])-float(frozen['terminal_h2_kg']))<1e-7)
        rows.append(dict(stress=stress,offset=offset,target_h2_kg=target,
            completed_steps=result['completed_steps'],strict_pass=result['strict_pass'],
            replay_matches_phase_r=reproducible,fc_guard_steps=sum(int(c.fc_guard_applied) for c in certs),
            cleaned_el_off_steps=sum(int(c.cleaned_el_off_kw>0) for c in certs),
            max_removed_el_kw=max((c.cleaned_el_off_kw for c in certs),default=0),
            status=result['status'],failure=result['failure']))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'phase_t_known_case_replay.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report=dict(status='GATE3_PHASE_T_OPT_IN_INTEGRATION_CANDIDATE',known_cases=4,
        known_strict_pass=sum(r['strict_pass'] for r in rows),
        replay_matches_phase_r=all(r['replay_matches_phase_r'] for r in rows),
        production_wiring_changed=False,plant_modified=False,solver_tolerances_modified=False,
        gate3_closed=False,gate4_authorised=False,
        limitations='Known-case adapter replay only. Full 32-case independent integration campaign and production-path change control remain mandatory.')
    (out/'gate3_closure_phase_t_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/gate3_closure_phase_r'))
    p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_t'))
    p.add_argument('--time-limit',type=float,default=12.)
    audit(**vars(p.parse_args()))
if __name__=='__main__':main()
