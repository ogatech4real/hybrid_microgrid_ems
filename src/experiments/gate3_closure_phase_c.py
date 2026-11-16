"""Gate 3 Closure Phase C: offline, hindsight-only terminal reachability audit.

This module DOES NOT modify, dispatch, or certify the causal controller. The
realised load/PV suffix is used solely for retrospective feasibility checks.
"""
from __future__ import annotations
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import pandas as pd
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import assess, validate_targets
from src.sim.microgrid_simulator import step

REQUEST = ('p_bat_ch', 'p_bat_dis', 'p_el', 'p_fc', 'p_dg')

def checkpoints_from_trace(trace, offset, hours, requested=None):
    """Only inspect observed states; never infer a non-executed terminal state."""
    available = {offset} | {int(t)+1 for t in trace['step_index']}
    candidates = [offset, offset+hours//2, offset+3*hours//4,
                  offset+hours-2, offset+hours-1]
    if requested is not None:
        candidates = [offset+int(i) for i in requested]
    return sorted(set(c for c in candidates if offset <= c < offset+hours and c in available))

def classify_reachability(rows):
    """A model infeasibility certificate is not physical impossibility."""
    if not rows: return 'NOT_ASSESSED'
    initial = rows[0]
    if initial['status'] != 'OPTIMAL_ZERO_SHED':
        return 'INITIAL_TARGET_NOT_CERTIFIED_ZERO_SHED'
    later_bad = [r for r in rows[1:] if r['status'] != 'OPTIMAL_ZERO_SHED']
    return ('LOSS_OF_CERTIFIED_ORACLE_REACHABILITY_AT_SAMPLED_CHECKPOINT'
            if later_bad else 'CERTIFIED_ZERO_SHED_AT_SAMPLED_CHECKPOINTS')

def load_previous(source):
    source=Path(source)
    if source.is_dir():
        return ((source/'gate3gd_verification.json').read_bytes(),
                {p.name:p.read_bytes() for p in source.glob('*_dispatch.csv')})
    with zipfile.ZipFile(source) as z:
        names=z.namelist()
        reports=[n for n in names if n.endswith('/gate3gd_verification.json') or n=='gate3gd_verification.json']
        if len(reports)!=1:raise ValueError('Expected exactly one gate3gd_verification.json')
        return z.read(reports[0]),{Path(n).name:z.read(n) for n in names if n.endswith('_dispatch.csv')}

def reconstruct(trace, prm, state, load, pv, offset):
    """Re-execute requested controls; check every recorded post-state."""
    states={offset:state}
    expected=offset
    for r in trace.to_dict('records'):
        t=int(r['step_index'])
        if t!=expected:raise ValueError('Missing or duplicated step_index in trace')
        if any(pd.isna(r[f'{k}_requested_kw']) for k in REQUEST):
            raise ValueError('Missing requested action')
        a={f'{k}_kw':float(r[f'{k}_requested_kw']) for k in REQUEST}
        a.update({k:int(r[k]) for k in ('u_el','u_fc','u_dg')})
        state,ledger=step(state,float(load[t]),float(pv[t]),a,prm)
        if abs(state.battery.soc-float(r['soc']))>1e-5 or abs(state.h2.m_kg-float(r['h2_kg']))>1e-5:
            raise ValueError(f'Failed state reconstruction at step {t}')
        states[t+1]=state
        expected+=1
    return states

def run(*, source=Path('results/gate3_closure_phase_b'),plant='P4',
        offset=2496,hours=24,profile='evening_peak',h2_target=2.,soc=.5,
        checkpoints=None,time_limit=12.,out=Path('results/gate3_closure_phase_c')):
    if hours<2 or offset<24 or time_limit<=0:raise ValueError('Invalid audit settings')
    report_bytes, files=load_previous(source)
    report=json.loads(report_bytes)
    if (report.get('plant'),report.get('offset'),report.get('hours'),report.get('profile')) != (plant,offset,hours,profile):
        raise ValueError('Source experiment metadata mismatch')
    matches=[r for r in report['experimental_runs'] if abs(float(r['target_soc'])-soc)<1e-9 and abs(float(r['target_h2_kg'])-h2_target)<1e-9]
    if len(matches)!=1:raise ValueError('Exactly one target trajectory required')
    run_report=matches[0]
    name=f'soc_{soc:.3f}_h2_{h2_target:.3f}'.replace('.','p')+'_dispatch.csv'
    if name not in files:raise FileNotFoundError(name)
    trace=pd.read_csv(io.BytesIO(files[name]))
    if len(trace)!=run_report['completed_steps']:raise ValueError('Trace and report length mismatch')
    prm,initial=build_case(plant)
    _,loads,pvs=load_case(profile=profile)
    if offset+hours>len(loads):raise ValueError('Experiment exceeds timeseries')
    band=validate_targets(soc,h2_target,prm,float(run_report['soc_slack']),float(run_report['h2_slack_kg']))
    states=reconstruct(trace,prm,initial,loads,pvs,offset)
    checks=checkpoints_from_trace(trace,offset,hours,checkpoints)
    rows=[]
    for t in checks:
        a=assess(states[t],prm,loads[t:offset+hours].tolist(),pvs[t:offset+hours].tolist(),
                 soc,h2_target,soc_slack=float(run_report['soc_slack']),
                 h2_slack=float(run_report['h2_slack_kg']),time_limit=time_limit)
        rows.append({'step_index':t,'hours_remaining':offset+hours-t,
                     'observed_soc':float(states[t].battery.soc),
                     'observed_h2_kg':float(states[t].h2.m_kg),**a})
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'oracle_checkpoint_screen.csv',index=False)
    verdict=classify_reachability(rows)
    result={'status':'GATE3_CLOSURE_PHASE_C_RETROSPECTIVE_ORACLE_ONLY',
            'source_sha256':hashlib.sha256(report_bytes).hexdigest(),
            'trace_sha256':hashlib.sha256(files[name]).hexdigest(),
            'plant':plant,'profile':profile,'offset':offset,'hours':hours,
            'target_soc':soc,'target_h2_kg':h2_target,
            'source_status':run_report['status'],'source_completed_steps':len(trace),
            'source_failure':run_report['failure'],
            'reconstructed_observed_states':len(states),
            'checkpoints_evaluated':len(rows),'verdict':verdict,
            'first_sampled_nonzero_shed_or_uncertified':next((r['step_index'] for r in rows[1:] if r['status']!='OPTIMAL_ZERO_SHED'),None),
            'oracle_reaches_initial_target_zero_shed': bool(rows and rows[0]['status']=='OPTIMAL_ZERO_SHED'),
            'information_policy':'OFFLINE ORACLE: realised future demand/PV used only for forensic test; prohibited for causal control',
            'causal_controller_modified':False,'fallback_or_relaxation_introduced':False,
            'validated_fuel_savings_claim_admissible':False,
            'limitations':'Sampled checkpoint states only. Non-optimal MILP may be time-limit/solver uncertainty; optimizer infeasibility applies to this mathematical model, not all physical policies. This does not prove the exact hour of lost reachability or causal controller optimality.',
            'checkpoint_results':rows}
    (out/'gate3_closure_phase_c_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/gate3_closure_phase_b'))
    p.add_argument('--plant',default='P4',choices=['P4'])
    p.add_argument('--profile',default='evening_peak',choices=['flat','evening_peak','dual_peak'])
    p.add_argument('--offset',type=int,default=2496)
    p.add_argument('--hours',type=int,default=24)
    p.add_argument('--soc',type=float,default=.5)
    p.add_argument('--h2-target',type=float,default=2.)
    p.add_argument('--checkpoints',nargs='+',type=int)
    p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_c'))
    result=run(**vars(p.parse_args()))
    print(json.dumps({k:v for k,v in result.items() if k!='checkpoint_results'},indent=2))
if __name__=='__main__':main()
