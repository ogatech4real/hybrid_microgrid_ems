"""Phase N: read-only capture of actual MILP fuel-cell rows at the failing step."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from src.experiments.gate3_closure_phase_f import capture_solvers
from src.experiments.gate3_closure_phase_i import planning_inputs
from src.experiments.gate3_closure_phase_k import STRESSES, stress_trajectories
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets
from src.controllers.milp_deterministic import optimize
from src.sim.microgrid_simulator import step


def inspect_snapshot(snapshot, min_kw, hcons, dt):
    """Identify actual minimum FC row by its variable coefficients, not row index."""
    names=list(snapshot['names']); ix={name:i for i,name in enumerate(names)}
    fc=ix['fc[0]']; uf=ix['uf[0]']; h2=ix['h2[0]']; x=snapshot['x']
    if x is None: raise RuntimeError('No certified secondary solution to inspect')
    records=[]
    for r,(terms,lo,hi) in enumerate(snapshot['rows']):
        kind=None
        if abs(terms.get(fc,0)-1)<1e-12 and abs(terms.get(uf,0)+min_kw)<1e-12 and len(terms)==2 and np.isfinite(lo) and abs(lo)<1e-12:kind='FC_MIN_COMMITMENT'
        if fc in terms and h2 in terms and abs(terms[fc]-dt*hcons)<1e-12 and abs(terms[h2]-1)<1e-12:kind='HYDROGEN_TRANSITION'
        if kind is None:continue
        lhs=sum(float(c)*float(x[i]) for i,c in terms.items())
        residual=max(0.,lo-lhs) if np.isfinite(lo) else 0.
        residual=max(residual,max(0.,lhs-hi) if np.isfinite(hi) else 0.)
        records.append(dict(row_type=kind,row_index=r,lhs=lhs,lower=lo,upper=hi,raw_violation=residual,
                            row_scale=max(1.,max(map(abs,terms.values()))),
                            scaled_violation=residual/max(1.,max(map(abs,terms.values()))),
                            variable_coefficients=';'.join(f'{names[i]}:{c:.16g}' for i,c in terms.items())))
    if not any(v['row_type']=='FC_MIN_COMMITMENT' for v in records): raise RuntimeError('Minimum fuel-cell row not found')
    if not any(v['row_type']=='HYDROGEN_TRANSITION' for v in records): raise RuntimeError('Hydrogen transition row not found')
    return records,dict(continuous_fc_kw=float(x[fc]),continuous_uf=float(x[uf]),reported_fc_kw=max(0.,float(x[fc])),rounded_uf=int(round(x[uf])),
                        fc_min_violation_kw=max(0.,min_kw*round(x[uf])-float(x[fc])))


def audit(*,offset=5200,step_index=5205,targets=(0.,2.),hours=24,horizon=12,soc=.5,margin_kw=.0001,
          time_limit=12.,profile='evening_peak',out=Path('results/gate3_closure_phase_n')):
    if not (0<=offset<=step_index<offset+hours and horizon>=1 and time_limit>0 and margin_kw==.0001):raise ValueError('Invalid frozen Phase N parameters')
    prm,_=build_case('P4');_,loads,pvs=load_case(profile=profile)
    scale_l,scale_p=STRESSES['load_plus_5pct']; sl,sp=stress_trajectories(loads,pvs,scale_l,scale_p)
    if offset+hours>len(sl):raise ValueError('Out-of-bounds requested window')
    rows=[];cases=[]
    for target in targets:
        band=validate_targets(soc,float(target),prm,.005,.25);_,state=build_case('P4')
        for t in range(offset,step_index+1):
            remain=offset+hours-t; n=min(remain,horizon)
            fl,fp=planning_inputs(sl,sp,t,n,margin_kw)
            with capture_solvers() as snapshots:
                sol=optimize(state,fl,fp,prm,time_limit_s=time_limit,**(band if remain<=horizon else {}))
            if len(snapshots)!=2:raise RuntimeError('Expected primary and secondary solver snapshots')
            if t==step_index:
                hcons=1/(prm.fuelcell.eta*prm.hydrogen.lhv_kwh_per_kg)
                data,extract=inspect_snapshot(snapshots[-1],prm.fuelcell.p_kw_min,hcons,prm.dt_h)
                actual,ledger=step(state,float(sl[t]),float(sp[t]),sol.action,prm)
                cap=state.h2.m_kg*prm.fuelcell.eta*prm.hydrogen.lhv_kwh_per_kg/prm.dt_h
                for entry in data:rows.append(dict(target_h2_kg=float(target),step_index=t,**entry))
                cases.append(dict(target_h2_kg=float(target),step_index=t,previous_h2_kg=float(state.h2.m_kg),
                    h2_power_cap_kw=float(cap),fuelcell_min_kw=float(prm.fuelcell.p_kw_min),
                    **extract,requested_action_fc_kw=float(sol.action['p_fc_kw']),requested_action_uf=int(sol.action['u_fc']),
                    actual_fc_kw=float(ledger['p_fc_kw']),actual_unserved_kw=float(ledger['p_unserved_kw']),
                    actual_h2_kg=float(actual.h2.m_kg),planned_h2_kg=float(sol.planned[0]['planned_h2_kg']),
                    min_fc_row_violation=max(r['raw_violation'] for r in data if r['row_type']=='FC_MIN_COMMITMENT'),
                    h2_row_violation=max(r['raw_violation'] for r in data if r['row_type']=='HYDROGEN_TRANSITION')))
                break
            state,led=step(state,float(sl[t]),float(sp[t]),sol.action,prm)
            if max(abs(state.battery.soc-sol.planned[0]['planned_soc']),abs(state.h2.m_kg-sol.planned[0]['planned_h2_kg']))>1e-3:
                raise RuntimeError(f'Unexpected earlier model/plant mismatch at step {t}')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'fuelcell_milp_rows.csv',index=False)
    pd.DataFrame(cases).to_csv(out/'fuelcell_milp_cases.csv',index=False)
    report=dict(status='GATE3_PHASE_N_MILP_ROW_LEVEL_AUDIT',decision='DIAGNOSIS_ONLY',cases=cases,
        source_sha256={str(f):hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ['src/controllers/milp_deterministic.py','src/sim/microgrid_simulator.py','src/models/fuelcell.py']},
        controller_modified=False,plant_modified=False,solver_tolerances_modified=False,hard_terminal_relaxed=False,
        correction_authorised=False,gate3_closed=False,
        caveat='Raw and coefficient-scaled constraint residuals do not disclose internal HiGHS feasibility decisions. Candidate correction requires separate shadow validation.')
    (out/'gate3_closure_phase_n_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2));return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--offset',type=int,default=5200);p.add_argument('--step-index',type=int,default=5205)
    p.add_argument('--targets',type=float,nargs='+',default=[0.,2.]);p.add_argument('--hours',type=int,default=24)
    p.add_argument('--horizon',type=int,default=12);p.add_argument('--soc',type=float,default=.5)
    p.add_argument('--margin-kw',type=float,default=.0001);p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--profile',default='evening_peak');p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_n'))
    audit(**vars(p.parse_args()))
if __name__=='__main__':main()
