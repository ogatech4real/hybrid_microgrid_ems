"""Gate 3 Phase U: opt-in executable adapter full 32-case frozen integration replay.

No changes to production wiring, MILP model, solver tolerances or plant.
The replay uses Phase T's adapter for every requested first-hour dispatch.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch
from src.controllers import milp_deterministic as controller
from src.controllers.gate3_executable_dispatch import optimize_executable
from src.experiments import gate3_closure_phase_o as phase_o
from src.experiments.gate3_closure_phase_j import assessed_success
from src.experiments.gate3_closure_phase_k import STRESSES, stress_trajectories
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets

OFFSETS=(1200,3200,5200,7200)
TARGETS=(0.,2.)
FROZEN_MARGIN_KW=0.0001
FROZEN_HOURS=24
FROZEN_HORIZON=12
FROZEN_SOC=.5
COMPARE_TOL=1e-7
CASE_COLS=('stress','offset','target_h2_kg','policy','status','completed_steps','hours',
           'strict_pass','joint_reserve_met','engineering_unserved_kwh','el_clipping_kwh',
           'terminal_soc','terminal_h2_kg','generic_fuel_l_diagnostic',
           'fc_guard_steps','cleaned_el_off_steps','max_removed_el_off_kw',
           'replay_matches_phase_r','replay_difference','failure')
TRACE_COLS=('stress','offset','target_h2_kg','step_index','fc_cap_kw','fc_min_kw',
            'fc_requested_kw','fc_commitment','fc_executed_kw','unserved_kwh',
            'el_clipping_kwh','soc','h2_kg','state_mismatch','balance_residual_kw',
            'fuel_l_diagnostic')

def as_bool(v):
    if isinstance(v,bool):return v
    if str(v).strip().lower() in ('true','1'):return True
    if str(v).strip().lower() in ('false','0'):return False
    raise ValueError('Invalid boolean evidence: '+repr(v))

def matrix_key(stress,offset,target):
    return stress,int(offset),float(target)

def read_frozen_cases(source):
    path=Path(source)/'certified_cases.csv'
    with path.open(newline='',encoding='utf-8-sig') as f:records=list(csv.DictReader(f))
    expected={}
    for r in records:
        if r['policy']!='shadow_fc_el_certified':continue
        key=matrix_key(r['stress'],r['offset'],r['target_h2_kg'])
        if key in expected:raise ValueError('Duplicate frozen Phase R case: '+str(key))
        expected[key]=r
    keys={matrix_key(s,o,t) for s in STRESSES for t in TARGETS for o in OFFSETS}
    if set(expected)!=keys:raise ValueError('Frozen Phase R reference must have the exact 32-case matrix')
    return expected,path

def compare_case(result,frozen):
    reasons=[]
    for k in ('status','completed_steps','hours','joint_reserve_met','strict_pass'):
        current=result[k]; old=frozen[k]
        if k in ('strict_pass','joint_reserve_met'):same=bool(current)==as_bool(old)
        elif k in ('completed_steps','hours'):same=int(current)==int(old)
        else:same=str(current)==str(old)
        if not same:reasons.append(k)
    for k in ('engineering_unserved_kwh','el_clipping_kwh','terminal_soc','terminal_h2_kg'):
        a,b=float(result[k]),float(frozen[k])
        if not (math.isfinite(a) and math.isfinite(b) and abs(a-b)<=COMPARE_TOL):reasons.append(k)
    return not reasons, '|'.join(reasons)

def verify_matrix(rows, traces):
    if len(rows)!=32 or len({matrix_key(r['stress'],r['offset'],r['target_h2_kg']) for r in rows})!=32:
        raise ValueError('Incomplete or duplicated integrated case matrix')
    checks=[]
    for r in rows:
        key=matrix_key(r['stress'],r['offset'],r['target_h2_kg'])
        segment=[t for t in traces if matrix_key(t['stress'],t['offset'],t['target_h2_kg'])==key]
        indices=[int(t['step_index']) for t in segment]
        expected=list(range(int(r['offset']),int(r['offset'])+int(r['completed_steps'])))
        checks.append(dict(stress=r['stress'],offset=r['offset'],target_h2_kg=r['target_h2_kg'],
            trace_steps_match=indices==expected,
            trace_unserved_match=math.isclose(sum(float(t['unserved_kwh']) for t in segment),float(r['engineering_unserved_kwh']),abs_tol=1e-9),
            trace_clip_match=math.isclose(sum(float(t['el_clipping_kwh']) for t in segment),float(r['el_clipping_kwh']),abs_tol=1e-9),
            max_balance_residual_kw=max((abs(float(t['balance_residual_kw'])) for t in segment),default=math.inf),
            max_state_mismatch=max((float(t['state_mismatch']) for t in segment),default=math.inf)))
    return checks

def audit(*,source=Path('results/gate3_closure_phase_r'),out=Path('results/gate3_closure_phase_u'),
          time_limit=12.,profile='evening_peak'):
    source,out=Path(source),Path(out)
    if not time_limit>0:raise ValueError('time_limit must be positive')
    expected,source_path=read_frozen_cases(source)
    params,_=build_case('P4');_,loads,pvs=load_case(profile=profile)
    if max(OFFSETS)+FROZEN_HOURS>len(loads):raise ValueError('Dataset shorter than frozen holdout')
    bands={t:validate_targets(FROZEN_SOC,t,params,.005,.25) for t in TARGETS}
    rows=[];traces=[]
    for stress,(load_scale,pv_scale) in STRESSES.items():
        sl,sp=stress_trajectories(loads,pvs,load_scale,pv_scale)
        for target in TARGETS:
            for offset in OFFSETS:
                certs=[]
                orig=controller.optimize
                def adapted(*a,**kw):
                    solution,certificate=optimize_executable(*a,_optimizer=orig,**kw)
                    certs.append(certificate)
                    return solution
                with patch.object(controller,'optimize',adapted):
                    result,trace=phase_o.run_case(params,sl,sp,offset,FROZEN_HOURS,
                            FROZEN_HORIZON,bands[target],time_limit,False)
                result['strict_pass']=bool(assessed_success(result))
                key=matrix_key(stress,offset,target)
                agrees,difference=compare_case(result,expected[key])
                rows.append(dict(stress=stress,offset=offset,target_h2_kg=target,
                    policy='integrated_opt_in_adapter',**result,
                    fc_guard_steps=sum(int(c.fc_guard_applied) for c in certs),
                    cleaned_el_off_steps=sum(int(c.cleaned_el_off_kw>0) for c in certs),
                    max_removed_el_off_kw=max((c.cleaned_el_off_kw for c in certs),default=0.),
                    replay_matches_phase_r=agrees,replay_difference=difference,
                    ))
                traces.extend(dict(stress=stress,offset=offset,target_h2_kg=target,**rec) for rec in trace)
    checks=verify_matrix(rows,traces)
    strict=sum(int(as_bool(r['strict_pass'])) for r in rows)
    matches=sum(int(r['replay_matches_phase_r']) for r in rows)
    integrity=all(c['trace_steps_match'] and c['trace_unserved_match'] and c['trace_clip_match']
        and c['max_balance_residual_kw']<=1e-6 and c['max_state_mismatch']<=1e-3 for c in checks)
    accepted= strict==32 and matches==32 and integrity and all(r['completed_steps']==24 and r['joint_reserve_met']
        and float(r['engineering_unserved_kwh'])==0 and float(r['el_clipping_kwh'])<=1e-7 for r in rows)
    out.mkdir(parents=True,exist_ok=True)
    def write_csv(name,records,columns):
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(records)
    write_csv('phase_u_integrated_cases.csv',rows,CASE_COLS)
    write_csv('phase_u_integrated_dispatch_trace.csv',traces,TRACE_COLS)
    write_csv('phase_u_integrity_checks.csv',checks,list(checks[0]))
    report=dict(status='GATE3_PHASE_U_FULL_OPT_IN_ADAPTER_REPLAY',
        decision='INTEGRATION_REPLAY_ACCEPTED_FOR_FORMAL_REVIEW' if accepted else 'INTEGRATION_REPLAY_NOT_ACCEPTED',
        case_count=len(rows),strict_pass_count=strict,replay_match_count=matches,
        trace_count=len(traces),integrity_all_pass=integrity,all_32_accepted=accepted,
        cleaned_el_off_steps=sum(r['cleaned_el_off_steps'] for r in rows),
        max_el_off_residual_removed_kw=max(r['max_removed_el_off_kw'] for r in rows),
        mismatched_cases=[dict(stress=r['stress'],offset=r['offset'],target_h2_kg=r['target_h2_kg'],
            strict_pass=r['strict_pass'],failure=r['failure'],replay_difference=r['replay_difference'])
            for r in rows if not(r['strict_pass'] and r['replay_matches_phase_r'])],
        frozen_phase_r_cases_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
        production_wiring_changed=False,plant_modified=False,solver_tolerances_modified=False,
        hard_terminals_relaxed=False,gate3_closed=False,gate4_authorised=False,
        caveat='Finite synthetic holdout only; this replay does not change production dispatch or certify operational deployment. Fuel-saving claims not evaluated.')
    (out/'gate3_closure_phase_u_verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/gate3_closure_phase_r'))
    p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_u'))
    p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--profile',default='evening_peak')
    audit(**vars(p.parse_args()))
if __name__=='__main__':main()
