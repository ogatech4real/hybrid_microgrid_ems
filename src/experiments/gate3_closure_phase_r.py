"""Gate 3 Phase R: shadow-only conditional OFF-state electrolyser command certification.

Combines Phase O's first-step fuel-cell MILP guard with a measured, bounded
command-boundary correction.  Never changes MILP, plant, feasibility tolerances,
reserve requirements or the unchanged comparator. Small inactive EL residuals
are set to exactly zero ONLY in the shadow command; all resulting plant dispatch
is executed/rechecked in the simulator. Larger residuals are rejected, not hidden.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from src.controllers import milp_deterministic as controller
from src.experiments import gate3_closure_phase_o as phase_o
from src.experiments.gate3_closure_phase_j import assessed_success
from src.experiments.gate3_closure_phase_k import STRESSES, stress_trajectories
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets

MAX_OFF_EL_RESIDUAL_KW=1e-5
DEFAULT_OFFSETS=(1200,3200,5200,7200)
DEFAULT_TARGETS=(0.,2.)
MARGIN=.0001

def certify_el_off_action(action, max_residual_kw=MAX_OFF_EL_RESIDUAL_KW):
    """Exact zero only for an OFF electrolyser. Reject materially invalid commands.

    Mutates only shadow action dictionary, never an MILP primal solution or
    physical model. Returns the removed residual for auditable accounting.
    """
    u=int(action['u_el']); power=float(action['p_el_kw'])
    if u!=0 or power==0.:return 0.
    if not (0.<=power<=max_residual_kw):
        raise ArithmeticError('OFF-state electrolyser command exceeds frozen certification bound')
    action['p_el_kw']=0.
    return power

def run_shadow(prm,loads,pvs,offset,hours,horizon,band,time_limit):
    original_optimize=controller.optimize
    seen={'cleaned':0,'removed_kw_sum':0.,'largest_removed_kw':0.}
    def corrected_optimize(*args,**kwargs):
        solution=original_optimize(*args,**kwargs)
        if solution.status=='optimal':
            removed=certify_el_off_action(solution.action)
            if removed:
                seen['cleaned']+=1
                seen['removed_kw_sum']+=removed
                seen['largest_removed_kw']=max(seen['largest_removed_kw'],removed)
        return solution
    with patch.object(controller,'optimize',corrected_optimize):
        result,trace=phase_o.run_case(prm,loads,pvs,offset,hours,horizon,band,time_limit,True)
    result.update(cleaned_off_el_steps=seen['cleaned'],removed_off_el_power_kw_sum=seen['removed_kw_sum'],
                  max_removed_off_el_kw=seen['largest_removed_kw'])
    return result,trace

def audit(*,profile='evening_peak',offsets=DEFAULT_OFFSETS,targets=DEFAULT_TARGETS,hours=24,
          horizon=12,soc=.5,margin_kw=MARGIN,time_limit=12.,out=Path('results/gate3_closure_phase_r')):
    offsets=tuple(int(x) for x in offsets);targets=tuple(float(x) for x in targets)
    if margin_kw!=MARGIN or hours!=24 or horizon!=12 or time_limit<=0 or not offsets or not targets or len(set(offsets))!=len(offsets) or len(set(targets))!=len(targets):
        raise ValueError('Phase R fixed matrix requires margin .0001, hours 24, horizon 12, distinct offsets/targets')
    prm,_=build_case('P4');_,loads,pvs=load_case(profile=profile)
    if min(offsets)<24 or max(offsets)+hours>len(loads):raise ValueError('Window offsets outside dataset')
    bands={t:validate_targets(soc,t,prm,.005,.25) for t in targets}
    rows=[];traces=[]
    for stress,scales in STRESSES.items():
        sl,sp=stress_trajectories(loads,pvs,*scales)
        for target in targets:
            for offset in offsets:
                for policy in ('unchanged','shadow_fc_el_certified'):
                    if policy=='unchanged':
                        result,trace=phase_o.run_case(prm,sl,sp,offset,hours,horizon,bands[target],time_limit,False)
                        result.update(cleaned_off_el_steps=0,removed_off_el_power_kw_sum=0.,max_removed_off_el_kw=0.)
                    else:
                        result,trace=run_shadow(prm,sl,sp,offset,hours,horizon,bands[target],time_limit)
                    case=dict(stress=stress,target_h2_kg=target,offset=offset,policy=policy,**result)
                    case['strict_pass']=bool(assessed_success(case))
                    rows.append(case)
                    traces.extend(dict(stress=stress,target_h2_kg=target,offset=offset,policy=policy,**t) for t in trace)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cases=pd.DataFrame(rows);cases.to_csv(out/'certified_cases.csv',index=False)
    pd.DataFrame(traces).to_csv(out/'certified_dispatch_trace.csv',index=False)
    pairs=[]
    for (stress,target,offset),grp in cases.groupby(['stress','target_h2_kg','offset'],sort=False):
        b=grp[grp.policy=='unchanged'].iloc[0];s=grp[grp.policy=='shadow_fc_el_certified'].iloc[0]
        admissible=bool(b.strict_pass and s.strict_pass)
        pairs.append(dict(stress=stress,target_h2_kg=target,offset=offset,
          unchanged_strict_pass=bool(b.strict_pass),certified_strict_pass=bool(s.strict_pass),
          both_strict_pass=admissible,
          fuel_difference_l_diagnostic_only=float(b.generic_fuel_l_diagnostic-s.generic_fuel_l_diagnostic) if admissible else None))
    pd.DataFrame(pairs).to_csv(out/'certified_paired_admissibility.csv',index=False)
    baseline=cases[cases.policy=='unchanged'];shadow=cases[cases.policy=='shadow_fc_el_certified']
    report=dict(status='GATE3_PHASE_R_SHADOW_COMMAND_CERTIFICATION',margin_kw=margin_kw,
       off_el_bound_kw=MAX_OFF_EL_RESIDUAL_KW,cases_per_policy=len(baseline),
       baseline_strict_pass=int(baseline.strict_pass.sum()),certified_strict_pass=int(shadow.strict_pass.sum()),
       certified_all_strict_pass=bool(shadow.strict_pass.all()),
       cleaned_el_off_steps=int(shadow.cleaned_off_el_steps.sum()),
       max_el_off_residual_removed_kw=float(shadow.max_removed_off_el_kw.max()),
       failed_certified_cases=shadow.loc[~shadow.strict_pass,['stress','target_h2_kg','offset','status','completed_steps','failure','engineering_unserved_kwh','el_clipping_kwh']].to_dict('records'),
       source_sha256={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in (
          'src/controllers/milp_deterministic.py','src/sim/microgrid_simulator.py',
          'src/experiments/gate3_closure_phase_o.py','src/experiments/gate3_closure_phase_r.py')},
       production_controller_modified=False,plant_modified=False,solver_tolerances_modified=False,
       hard_terminals_relaxed=False,gate3_closed=False,production_qualified=False,
       correction_selected_for_production=False,fuel_savings_claim_admissible=False,
       caveat='Shadow only. EL command cleaned post-optimisation under fixed 1e-5 kW bound; accepted only after plant execution, all reliability, accounting and terminal checks. Solver primal still contains original EL residual. Finite synthetic matrix is not operational qualification.')
    (out/'gate3_closure_phase_r_verification.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','failed_certified_cases')},indent=2))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',default='evening_peak');p.add_argument('--offsets',nargs='+',type=int,default=list(DEFAULT_OFFSETS))
    p.add_argument('--targets',nargs='+',type=float,default=list(DEFAULT_TARGETS))
    p.add_argument('--hours',type=int,default=24);p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--soc',type=float,default=.5);p.add_argument('--margin-kw',type=float,default=MARGIN)
    p.add_argument('--time-limit',type=float,default=12.);p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_r'))
    audit(**vars(p.parse_args()))
if __name__=='__main__':main()
