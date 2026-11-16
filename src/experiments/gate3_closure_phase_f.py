"""G3 Closure Phase F: inspect actual MILP row residuals and suffix transfer.

Forensic use only. The original optimiser is invoked without modifying its equations.
The private _LP.solve is instrumented to capture constructed matrices and solutions.
The two-hour oracle uses realised observations, never fed to causal control.
"""
from __future__ import annotations
import argparse, contextlib, hashlib, io, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import src.controllers.milp_deterministic as milpmod
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets
from src.experiments.gate3_closure_phase_c import load_previous, reconstruct
from src.sim.microgrid_simulator import step

@contextlib.contextmanager
def capture_solvers():
    original=milpmod._LP.solve
    records=[]
    def wrapped(self, objective, time_limit):
        res=original(self,objective,time_limit)
        records.append({'names':tuple(self.names),'lb':np.asarray(self.lb,dtype=float).copy(),
                        'ub':np.asarray(self.ub,dtype=float).copy(),'integer':np.asarray(self.integer).copy(),
                        'rows':[(dict(c),float(l),float(h)) for c,l,h in self.rows],
                        'x':None if res.x is None else np.asarray(res.x,dtype=float).copy(),
                        'status':int(res.status),'message':str(res.message)})
        return res
    milpmod._LP.solve=wrapped
    try:yield records
    finally:milpmod._LP.solve=original

def violations(snapshot, vector, tag, max_rows=None):
    """Evaluate lower/upper row inequalities, bounds and integrality (unscaled)."""
    if len(vector)!=len(snapshot['names']):raise ValueError('Vector/schema mismatch')
    out=[]
    for i,(terms,lo,hi) in enumerate(snapshot['rows']):
        lhs=sum(float(a)*float(vector[j]) for j,a in terms.items())
        deficit=max(0.,lo-lhs) if np.isfinite(lo) else 0.
        excess=max(0.,lhs-hi) if np.isfinite(hi) else 0.
        out.append({'source':tag,'kind':'row','index':i,'variables':'|'.join(snapshot['names'][j] for j in terms),
                    'lhs':lhs,'lower':lo,'upper':hi,'violation':max(deficit,excess)})
    for i,name in enumerate(snapshot['names']):
        v=float(vector[i]);lo=float(snapshot['lb'][i]);hi=float(snapshot['ub'][i])
        out.append({'source':tag,'kind':'bound','index':i,'variables':name,'lhs':v,'lower':lo,'upper':hi,
                    'violation':max(0.,lo-v,v-hi)})
        if snapshot['integer'][i]:
            out.append({'source':tag,'kind':'integer','index':i,'variables':name,'lhs':v,'lower':round(v),'upper':round(v),
                        'violation':abs(v-round(v))})
    return out if max_rows is None else sorted(out,key=lambda r:r['violation'],reverse=True)[:max_rows]

def suffix_vector(two,one):
    """Transfer original t=1 decision including binaries and state variables to t=0.

    start/stop are transferred as recorded; they are explicitly audited, not repaired.
    """
    if two['x'] is None:raise ValueError('Original plan lacks certificate')
    indexed=dict(zip(two['names'],two['x']))
    values=[]; missing=[]
    for name in one['names']:
        match=re.fullmatch(r'(.+)\[0\]',name)
        original=match.group(1)+'[1]' if match else name
        if original not in indexed:missing.append((name,original));values.append(float('nan'))
        else:values.append(float(indexed[original]))
    if missing:raise ValueError('Non-transferable suffix schema: '+repr(missing[:3]))
    return np.array(values)

def audit(*,source=Path('results/gate3_closure_phase_b'),plant='P4',profile='evening_peak',offset=2496,hours=24,horizon=12,decision_step=2518,soc=.5,h2_target=2.,time_limit=12.,out=Path('results/gate3_closure_phase_f')):
    if plant!='P4' or decision_step!=offset+hours-2 or horizon<1 or time_limit<=0:raise ValueError('Requires penultimate P4 decision and positive horizon/time limit')
    raw,files=load_previous(Path(source));report=json.loads(raw)
    if (report['plant'],report['profile'],report['offset'],report['hours'],report['horizon'])!=(plant,profile,offset,hours,horizon):raise ValueError('Phase B metadata mismatch')
    matched=[r for r in report['experimental_runs'] if abs(r['target_soc']-soc)<1e-9 and abs(r['target_h2_kg']-h2_target)<1e-9]
    if len(matched)!=1:raise ValueError('Exactly one requested target required')
    name=f'soc_{soc:.3f}_h2_{h2_target:.3f}'.replace('.','p')+'_dispatch.csv'
    if name not in files:raise FileNotFoundError(name)
    trace=pd.read_csv(io.BytesIO(files[name]));prm,initial=build_case(plant)
    _,loads,pvs=load_case(profile=profile);states=reconstruct(trace,prm,initial,loads,pvs,offset)
    before=states[decision_step];band=validate_targets(soc,h2_target,prm,matched[0]['soc_slack'],matched[0]['h2_slack_kg'])
    load=loads[decision_step:decision_step+2].tolist();pv=pvs[decision_step:decision_step+2].tolist()
    with capture_solvers() as original_records:
        plan=milpmod.optimize(before,load,pv,prm,time_limit_s=time_limit,**band)
    two=original_records[-1]
    keys=('p_bat_ch_kw','p_bat_dis_kw','p_el_kw','u_el','p_fc_kw','u_fc','p_dg_kw','u_dg')
    middle,ledger=step(before,float(load[0]),float(pv[0]),{k:plan.planned[0][k] for k in keys},prm)
    with capture_solvers() as suffix_records:
        try:suffix=milpmod.optimize(middle,load[1:],pv[1:],prm,time_limit_s=time_limit,**band);status='OPTIMAL'
        except RuntimeError as exc:status='INFEASIBLE' if 'infeasible' in str(exc).lower() else 'NOT_CERTIFIED'
    if not suffix_records:raise RuntimeError('Suffix MILP was not constructed')
    one=suffix_records[0] # primary model, without extra secondary rows
    candidate=suffix_vector(two,one)
    rows=violations(two,two['x'],'original_two_hour_solution')+violations(one,candidate,'transferred_suffix_against_fresh_primary')
    ordered=sorted((r for r in rows if r['source']=='transferred_suffix_against_fresh_primary'),key=lambda v:v['violation'],reverse=True)
    # Original t=1 planned intermediate state is a useful counterfactual; real state is kept separate.
    predicted_soc=float(plan.planned[0]['planned_soc']);predicted_h2=float(plan.planned[0]['planned_h2_kg'])
    # Print explicitly named max deviations, preserving even tiny numerical excesses.
    ranked=ordered[:30]
    output=Path(out);output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(output/'milp_constraint_residuals.csv',index=False)
    pd.DataFrame(ranked).to_csv(output/'top_suffix_violations.csv',index=False)
    pd.DataFrame([{'variable':k,'milp_predicted':v,'simulator_observed':obs,'delta':obs-v} for k,v,obs in [('soc',predicted_soc,middle.battery.soc),('h2_kg',predicted_h2,middle.h2.m_kg),('dg_u_on',plan.planned[0]['u_dg'],middle.dg.u_on),('el_u_on',plan.planned[0]['u_el'],middle.el.u_on),('fc_u_on',plan.planned[0]['u_fc'],middle.fc.u_on)]]).to_csv(output/'intermediate_state_differences.csv',index=False)
    by_kind={k:max((r['violation'] for r in ordered if r['kind']==k),default=0) for k in ['row','bound','integer']}
    result={'status':'GATE3_CLOSURE_PHASE_F_MATRIX_RESIDUAL_AUDIT',
            'source_sha256':hashlib.sha256(raw).hexdigest(),'trace_sha256':hashlib.sha256(files[name]).hexdigest(),
            'decision_step':decision_step,'oracle_future_information_used':True,
            'two_hour_solver_status':two['status'],'one_hour_solver_status':status,
            'original_plan_max_violation':max(r['violation'] for r in rows if r['source']=='original_two_hour_solution'),
            'transferred_suffix_max_violation':max(r['violation'] for r in ordered),
            'transferred_suffix_max_by_kind':by_kind,
            'worst_suffix_constraints':ranked[:8],
            'middle_predicted_soc':predicted_soc,'middle_observed_soc':float(middle.battery.soc),
            'middle_predicted_h2_kg':predicted_h2,'middle_observed_h2_kg':float(middle.h2.m_kg),
            'model_unchanged':True,'constraint_relaxation_introduced':False,
            'validated_fuel_savings_claim_admissible':False,
            'caveat':'Raw unscaled row violations only; transferring planned suffix against observed initial state is a candidate audit, not a certified infeasibility proof. Constraint rows are not semantically labelled.'}
    (output/'gate3_closure_phase_f_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='worst_suffix_constraints'},indent=2));return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/gate3_closure_phase_b'))
    p.add_argument('--plant',default='P4');p.add_argument('--profile',default='evening_peak')
    p.add_argument('--offset',type=int,default=2496);p.add_argument('--hours',type=int,default=24)
    p.add_argument('--horizon',type=int,default=12);p.add_argument('--decision-step',type=int,default=2518)
    p.add_argument('--soc',type=float,default=.5);p.add_argument('--h2-target',type=float,default=2.)
    p.add_argument('--time-limit',type=float,default=12.);p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_f'))
    audit(**vars(p.parse_args()))
if __name__=='__main__':main()
