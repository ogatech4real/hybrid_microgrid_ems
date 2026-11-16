"""Phase Q: read-only electrolyser OFF-state MILP row and command audit."""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.experiments import gate3_closure_phase_o as phase_o
from src.experiments.gate3_closure_phase_k import STRESSES, stress_trajectories
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets
from src.controllers import milp_deterministic as controller

CASES=(('load_plus_5pct',1221),('pv_minus_5pct',1215))
POLICIES=('unchanged','shadow_fc_guard')
OFFSET=1200
MARGIN=.0001

def extract_el_rows(model, result, *, scenario,policy,target_step,stage):
    """Extract exact optimiser primal values/rows; no modifications to x or MILP."""
    out=[]
    if result.x is None:return out
    x=np.asarray(result.x,dtype=float)
    el=model.names.index('el[0]');ue=model.names.index('ue[0]')
    for rid,(coeff,lo,hi) in enumerate(model.rows):
        if el not in coeff or ue not in coeff:continue
        if any(k not in (el,ue) for k in coeff):continue
        if len(coeff)!=2:continue
        a=float(coeff[el]);b=float(coeff[ue]);
        if abs(a-1)>1e-12:continue
        label='el_max_commitment' if b<0 and np.isfinite(hi) and not np.isfinite(lo) else ('el_min_commitment' if b<0 and np.isfinite(lo) and not np.isfinite(hi) else None)
        if label is None:continue
        lhs=sum(float(v)*float(x[k]) for k,v in coeff.items())
        violation=max(float(lo)-lhs if np.isfinite(lo) else 0.,lhs-float(hi) if np.isfinite(hi) else 0.,0.)
        scale=max(1.,max(abs(float(v)) for v in coeff.values()))
        out.append(dict(stress=scenario,policy=policy,target_h2_kg=0.,step_index=target_step,
            stage=stage,row_name=label,solver_status=int(result.status),solver_message=str(result.message),
            continuous_el_kw=float(x[el]),continuous_ue=float(x[ue]),
            row_index=rid,row_coeff_el=a,row_coeff_ue=b,row_lower=float(lo),row_upper=float(hi),
            row_lhs=lhs,row_violation=violation,coefficient_scaled_residual=violation/scale))
    return out

def audit(*,source=Path('results/gate3_closure_phase_p'),out=Path('results/gate3_closure_phase_q'),
          offset=OFFSET,hours=24,horizon=12,soc=.5,margin_kw=MARGIN,time_limit=12.,profile='evening_peak'):
    if offset!=OFFSET or hours!=24 or horizon!=12 or margin_kw!=MARGIN or time_limit<=0:
        raise ValueError('Phase Q freezes offset=1200, 24h, horizon=12, margin=.0001')
    source=Path(source)
    prior_file=source/'electrolyser_transition_audit.csv'
    if not prior_file.exists():raise FileNotFoundError(f'Phase P trace required: {prior_file}')
    previous=pd.read_csv(prior_file)
    prm,_=build_case('P4');_,loads,pvs=load_case(profile=profile)
    band=validate_targets(soc,0.,prm,.005,.25)
    rows=[];cases=[]
    orig_solve=controller._LP.solve
    orig_step=phase_o.step
    for stress,event_step in CASES:
        sl,sp=stress_trajectories(loads,pvs,*STRESSES[stress])
        for policy in POLICIES:
            calls=[0];execution=[]
            def observed_solve(lp,objective,limit):
                calls[0]+=1
                current_step=offset+(calls[0]-1)//2
                stage='primary' if calls[0]%2 else 'secondary'
                result=orig_solve(lp,objective,limit)
                if current_step==event_step:
                    rows.extend(extract_el_rows(lp,result,scenario=stress,policy=policy,target_step=event_step,stage=stage))
                return result
            def observed_step(state,load,pv,action,params):
                next_state,ledger=orig_step(state,load,pv,action,params)
                if offset+len(execution)==event_step:
                    execution.append(dict(command_el_kw=float(action['p_el_kw']),command_ue=int(action['u_el']),
                        plant_requested_el_kw=float(ledger['p_el_requested_kw']),plant_el_kw=float(ledger['p_el_kw']),
                        plant_ue=int(ledger['u_el']),el_clip_kwh=max(0.,float(ledger['p_el_requested_kw'])-float(ledger['p_el_kw']))*params.dt_h,
                        h2_before_kg=float(state.h2.m_kg),h2_after_kg=float(next_state.h2.m_kg),
                        power_balance_error_kw=float(ledger['p_balance_error_kw'])))
                else:execution.append(None)
                return next_state,ledger
            with patch.object(controller._LP,'solve',observed_solve),patch.object(phase_o,'step',observed_step):
                result,_=phase_o.run_case(prm,sl,sp,offset,hours,horizon,band,time_limit,shadow=policy=='shadow_fc_guard')
            obs=execution[event_step-offset] if len(execution)>event_step-offset else None
            old=previous.loc[(previous.stress==stress)&(previous.policy==policy)&
                 (previous.step_index==event_step)&(previous.offset==offset)&(previous.target_h2_kg==0)]
            if len(old)!=1:raise ValueError('Missing or duplicate Phase P event row')
            previous_row=old.iloc[0]
            observed_clip=obs['el_clip_kwh'] if obs else None
            cases.append(dict(stress=stress,policy=policy,offset=offset,target_h2_kg=0.,step_index=event_step,
                completed_steps=result['completed_steps'],status=result['status'],failure=str(result.get('failure')),
                primary_secondary_solve_calls=calls[0],command_recorded=obs is not None,
                **(obs or {}),phase_p_el_clipping_kwh=float(previous_row.el_clipping_kwh),
                clip_delta_kwh=observed_clip-float(previous_row.el_clipping_kwh) if obs else None))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'electrolyser_milp_rows.csv',index=False)
    pd.DataFrame(cases).to_csv(out/'electrolyser_milp_cases.csv',index=False)
    hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in
      ('src/controllers/milp_deterministic.py','src/sim/microgrid_simulator.py','src/experiments/gate3_closure_phase_o.py','src/experiments/gate3_closure_phase_q.py')}
    report=dict(status='GATE3_PHASE_Q_READ_ONLY_EL_OFF_STATE_MILP_AUDIT',cases=len(cases),milp_rows=len(rows),
        rows_by_case=[dict(stress=x['stress'],policy=x['policy'],step_index=x['step_index'],rows=sum(1 for r in rows if r['stress']==x['stress'] and r['policy']==x['policy']),
                            clip_delta_kwh=x['clip_delta_kwh'],status=x['status']) for x in cases],
        replay_reconciles_phase_p=bool(all(x['clip_delta_kwh'] is not None and abs(x['clip_delta_kwh'])<=1e-10 for x in cases)),
        source_trace_sha256=hashlib.sha256(prior_file.read_bytes()).hexdigest(),source_sha256=hashes,
        production_controller_modified=False,plant_modified=False,solver_tolerances_modified=False,
        correction_authorised=False,gate3_closed=False,
        caveat='Captures actual scipy MILP returned rows and power commands at two prespecified steps. Residuals do not disclose internal HiGHS acceptance thresholds. No command correction applied.')
    (out/'gate3_closure_phase_q_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/gate3_closure_phase_p'))
    p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_q'))
    p.add_argument('--offset',type=int,default=1200);p.add_argument('--hours',type=int,default=24)
    p.add_argument('--horizon',type=int,default=12);p.add_argument('--soc',type=float,default=.5)
    p.add_argument('--margin-kw',type=float,default=.0001);p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--profile',default='evening_peak')
    audit(**vars(p.parse_args()))
if __name__=='__main__':main()
