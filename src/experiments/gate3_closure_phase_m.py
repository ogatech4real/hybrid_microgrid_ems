"""Gate 3 Phase M: read-only fuel-cell minimum-power and inventory audit.

Consumes Phase L's recorded transition audit; does NOT execute or modify a controller.
Identifies the simulator's exact fuel-cell shutdown branch from measured state.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
from src.experiments.gate3b_predictive import build_case
from src.sim.microgrid_simulator import TOL
from src.models.fuelcell import enforce


def diagnose_row(row, prm):
    """Re-evaluate the EXISTING simulator's fuel-cell inventory checks, without mutation."""
    requested=float(row['action_p_fc_kw']); u_req=int(row['action_u_fc'])
    prior_h2=float(row['prior_h2_kg']); prev_kw=float(row['prior_fc_prev_kw'])
    previous_on=bool(int(row['prior_fc_on']))
    first_power, first_u=enforce(requested,u_req,prev_kw,prm.fuelcell,was_on=previous_on)
    cap=prior_h2*prm.fuelcell.eta*prm.hydrogen.lhv_kwh_per_kg/prm.dt_h
    minimum=prm.fuelcell.p_kw_min
    tol_branch=bool(first_u and cap+TOL<minimum)
    ramp_min=max(minimum,prev_kw-prm.fuelcell.ramp_kw_per_step) if previous_on else minimum
    if not first_u:
        effective_kw=0.0; effective_u=0; branch='CONVERTER_ENFORCE_OFF'
    elif tol_branch:
        effective_kw=0.0; effective_u=0; branch='HYDROGEN_CAP_BELOW_MINIMUM'
    elif cap<first_power:
        if cap+TOL>=ramp_min:
            effective_kw=cap; effective_u=1; branch='HYDROGEN_CAP_LIMITED'
        else:
            effective_kw=0.0; effective_u=0; branch='HYDROGEN_CAP_VIOLATES_RAMP_MINIMUM'
    else:
        effective_kw=first_power;effective_u=first_u;branch='REQUEST_ACCEPTED'
    h2_needed_for_min=minimum*prm.dt_h/(prm.fuelcell.eta*prm.hydrogen.lhv_kwh_per_kg)
    h2_needed_for_request=requested*prm.dt_h/(prm.fuelcell.eta*prm.hydrogen.lhv_kwh_per_kg)
    return {'stress':str(row['stress']),'target_h2_kg':float(row['target_h2_kg']),
        'step_index':int(row['step_index']),'prior_h2_kg':prior_h2,
        'request_fc_kw':requested,'request_fc_on':u_req,
        'enforce_fc_kw':first_power,'enforce_fc_on':first_u,
        'simulator_h2_power_cap_kw':cap,'fuelcell_min_kw':minimum,
        'cap_minus_min_kw':cap-minimum,'simulator_tolerance_kw':TOL,
        'min_h2_required_kg':h2_needed_for_min,
        'h2_shortfall_to_min_kg':max(0.,h2_needed_for_min-prior_h2),
        'h2_required_for_requested_kw_kg':h2_needed_for_request,
        'h2_shortfall_to_request_kg':max(0.,h2_needed_for_request-prior_h2),
        'simulator_branch':branch,'recomputed_fc_kw':effective_kw,
        'recomputed_fc_on':effective_u,
        'ledger_fc_kw':float(row['ledger_p_fc_kw']),
        'ledger_fc_on':int(row['ledger_u_fc']),
        'branch_matches_ledger':abs(effective_kw-float(row['ledger_p_fc_kw']))<1e-8 and effective_u==int(row['ledger_u_fc']),
        'planned_h2_kg':float(row['planned_h2_kg']),
        'executed_h2_kg':float(row['executed_h2_kg']),
        'state_h2_difference_kg':float(row['h2_error_kg']),
        'ledger_unserved_kw':float(row['ledger_p_unserved_kw']),
        'mismatch_guard_tripped':str(row['mismatch_guard_tripped']).lower()=='true',
        'minimum_load_rejection':tol_branch}


def audit(source=Path('results/gate3_closure_phase_l'),out=Path('results/gate3_closure_phase_m')):
    source=Path(source);out=Path(out)
    source_file=source/'transition_audit.csv'
    if not source_file.is_file():raise FileNotFoundError(f'Phase L source missing: {source_file}')
    original=pd.read_csv(source_file)
    required=['stress','target_h2_kg','step_index','prior_h2_kg','prior_fc_prev_kw',
        'prior_fc_on','action_p_fc_kw','action_u_fc','ledger_p_fc_kw','ledger_u_fc',
        'planned_h2_kg','executed_h2_kg','h2_error_kg','ledger_p_unserved_kw','mismatch_guard_tripped']
    missing=[c for c in required if c not in original.columns]
    if missing:raise ValueError('Missing Phase L trace columns: '+','.join(missing))
    failure=original[(original['step_index']==5205)&(original['stress']=='load_plus_5pct')]
    if len(failure)!=2 or set(failure['target_h2_kg'])!={0.,2.}:
        raise ValueError('Expected both recorded Phase L failure cases at step 5205')
    prm,_=build_case('P4')
    selected=original[(original['step_index']==5205)&original['stress'].isin(['nominal','load_plus_5pct','combined_5pct'])].copy()
    results=pd.DataFrame([diagnose_row(r,prm) for _,r in selected.iterrows()])
    if len(results)!=6:raise ValueError('Expected six recorded scenario/target comparisons')
    if not results['branch_matches_ledger'].all():raise ValueError('Simulator branch reconstruction did not match recorded ledger')
    failures=results[(results.stress=='load_plus_5pct') & results.mismatch_guard_tripped]
    exact_match=len(failures)==2 and failures.minimum_load_rejection.all() and (failures.simulator_branch=='HYDROGEN_CAP_BELOW_MINIMUM').all()
    out.mkdir(parents=True,exist_ok=True)
    results.to_csv(out/'fuelcell_feasibility_comparison.csv',index=False)
    original_sha=hashlib.sha256(source_file.read_bytes()).hexdigest()
    fingerprint={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (
      'src/controllers/milp_deterministic.py','src/sim/microgrid_simulator.py','src/models/fuelcell.py')}
    verdict='MINIMUM_POWER_INVENTORY_THRESHOLD_CONFIRMED' if exact_match else 'FAILURE_MECHANISM_NOT_FULLY_REPRODUCED'
    result={'status':'GATE3_PHASE_M_READ_ONLY_FUELCELL_FEASIBILITY_AUDIT','verdict':verdict,
        'phase_l_trace_sha256':original_sha,'case_count':len(results),'failure_cases':len(failures),
        'rejected_failure_cases':int(failures.minimum_load_rejection.sum()),
        'all_branches_match_ledger':bool(results.branch_matches_ledger.all()),
        'failed_cases':failures[['target_h2_kg','prior_h2_kg','request_fc_kw','simulator_h2_power_cap_kw','fuelcell_min_kw','cap_minus_min_kw','h2_shortfall_to_min_kg','simulator_branch','ledger_unserved_kw']].to_dict('records'),
        'source_sha256':fingerprint,'controller_modified':False,'plant_modified':False,
        'solver_tolerances_modified':False,'hard_terminal_relaxed':False,
        'correction_authorised':False,'gate3_closed':False,
        'limitations':'Reconstruction from recorded Phase L rows; underlying optimizer tolerance/scaling still needs row-level investigation before any correction. No causal performance or fuel saving claim.'}
    (out/'gate3_closure_phase_m_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/gate3_closure_phase_l'))
    p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_m'))
    args=p.parse_args();audit(args.source,args.out)

if __name__=='__main__':main()
