"""Gate 3 Phase P: read-only paired electrolyser-clipping causality audit.

Replays the two prespecified offset-1200, zero-H2-target stress scenarios using
unchanged and Phase-O shadow policies; instruments the existing plant step
without modifying or bypassing its control, equations, or safety rules.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from src.experiments import gate3_closure_phase_o as phase_o
from src.experiments.gate3_closure_phase_k import STRESSES, stress_trajectories
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets

SELECTED=('load_plus_5pct','pv_minus_5pct')
POLICIES=('unchanged','shadow_fc_guard')
THRESHOLD=1e-7


def identify_clip_cause(ledger, action, dt_h):
    """Describe observed plant quantities, without guessing an internal branch."""
    requested=float(ledger['p_el_requested_kw'])
    executed=float(ledger['p_el_kw'])
    clip=max(0.,requested-executed)*dt_h
    return dict(el_requested_kw=requested,el_executed_kw=executed,
                el_clipping_kwh=clip,
                p_comp_kw=float(ledger['p_comp_kw']),
                p_pv_used_kw=float(ledger['p_pv_used_kw']),
                p_dg_kw=float(ledger['p_dg_kw']),
                p_fc_kw=float(ledger['p_fc_kw']),
                p_dis_kw=float(ledger['p_bat_dis_kw']),
                p_ch_kw=float(ledger['p_bat_ch_kw']),
                p_unserved_kw=float(ledger['p_unserved_kw']),
                p_balance_error_kw=float(ledger['p_balance_error_kw']))


def audit(*,source=Path('results/gate3_closure_phase_o'),out=Path('results/gate3_closure_phase_p'),
          profile='evening_peak',offset=1200,hours=24,horizon=12,soc=.5,
          margin_kw=.0001,time_limit=12.,verify_source=True):
    if offset!=1200 or hours!=24 or horizon!=12 or margin_kw!=phase_o.SELECTED_MARGIN_KW or time_limit<=0:
        raise ValueError('Phase P freezes offset=1200, hours=24, horizon=12, margin=.0001')
    source=Path(source);old_cases=source/'shadow_cases.csv';old_trace=source/'shadow_dispatch_trace.csv'
    if verify_source and (not old_cases.exists() or not old_trace.exists()):
        raise FileNotFoundError('Phase O case and trace CSV required for replay comparison')
    prm,_=build_case('P4');_,loads,pvs=load_case(profile=profile)
    band=validate_targets(soc,0.,prm,.005,.25)
    records=[];runs=[];comparisons=[]
    recorded=pd.read_csv(old_trace) if verify_source else pd.DataFrame()
    source_cases=pd.read_csv(old_cases) if verify_source else pd.DataFrame()
    for scenario in SELECTED:
        sl,sp=stress_trajectories(loads,pvs,*STRESSES[scenario])
        for policy in POLICIES:
            instrumentation=[]
            original_step=phase_o.step
            def traced_step(state,load,pv,action,params):
                next_state,ledger=original_step(state,load,pv,action,params)
                t=offset+len(instrumentation)
                item=dict(stress=scenario,policy=policy,target_h2_kg=0.,offset=offset,step_index=t,
                    load_kw=float(load),pv_kw=float(pv),
                    h2_before_kg=float(state.h2.m_kg),h2_after_kg=float(next_state.h2.m_kg),
                    soc_before=float(state.battery.soc),soc_after=float(next_state.battery.soc),
                    u_el_requested=int(action['u_el']),u_el_executed=int(ledger['u_el']),
                    **identify_clip_cause(ledger,action,params.dt_h))
                item['hydrogen_delta_kg']=item['h2_after_kg']-item['h2_before_kg']
                item['load_priority_power_gap_kw']=max(0.,item['el_requested_kw']-item['el_executed_kw'])
                instrumentation.append(item)
                return next_state,ledger
            with patch.object(phase_o,'step',traced_step):
                result,accepted=phase_o.run_case(prm,sl,sp,offset,hours,horizon,band,time_limit,
                                                 shadow=(policy=='shadow_fc_guard'))
            # instrumentation retains a rejected physical step if a mismatch guard stops the replay.
            records.extend(instrumentation)
            case=dict(stress=scenario,policy=policy,offset=offset,target_h2_kg=0.,
                      status=result['status'],completed_steps=result['completed_steps'],
                      step_attempts=len(instrumentation),replay_total_clip_kwh=sum(r['el_clipping_kwh'] for r in instrumentation),
                      accepted_total_clip_kwh=result['el_clipping_kwh'],
                      terminal_h2_kg=result['terminal_h2_kg'],terminal_soc=result['terminal_soc'],
                      unserved_kwh=result['engineering_unserved_kwh'],
                      reserve_met=result['joint_reserve_met'],
                      strict_pass=bool(phase_o.assessed_success(result)),
                      failure=result['failure'])
            if verify_source:
                prior=source_cases.loc[(source_cases.stress==scenario)&(source_cases.policy==policy)&
                         (source_cases.target_h2_kg==0)&(source_cases.offset==offset)]
                if len(prior)!=1:raise ValueError('Missing or duplicated original Phase O case')
                p=prior.iloc[0]
                case['phase_o_total_clip_kwh']=float(p.el_clipping_kwh)
                case['phase_o_strict_pass']=str(p.strict_pass).lower()=='true'
                case['clip_reproduction_error_kwh']=case['accepted_total_clip_kwh']-float(p.el_clipping_kwh)
                earlier=recorded.loc[(recorded.stress==scenario)&(recorded.policy==policy)&
                     (recorded.target_h2_kg==0)&(recorded.offset==offset)]
                prior_by_step=earlier.set_index('step_index')
                for row in instrumentation:
                    if row['step_index'] in prior_by_step.index:
                        delta=row['el_clipping_kwh']-float(prior_by_step.loc[row['step_index'],'el_clipping_kwh'])
                        comparisons.append(dict(stress=scenario,policy=policy,step_index=row['step_index'],
                            replay_clipping_kwh=row['el_clipping_kwh'],phase_o_clipping_kwh=float(prior_by_step.loc[row['step_index'],'el_clipping_kwh']),
                            difference_kwh=delta))
            runs.append(case)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(out/'electrolyser_transition_audit.csv',index=False)
    pd.DataFrame(runs).to_csv(out/'electrolyser_case_comparison.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'phase_o_trace_reconciliation.csv',index=False)
    clip_events=[r for r in records if r['el_clipping_kwh']>1e-12]
    hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in
            ('src/controllers/milp_deterministic.py','src/sim/microgrid_simulator.py',
             'src/experiments/gate3_closure_phase_o.py','src/experiments/gate3_closure_phase_p.py')}
    report=dict(status='GATE3_PHASE_P_READ_ONLY_EL_CLIPPING_CAUSALITY_AUDIT',
        cases=len(runs),clip_events=len(clip_events),max_clip_kwh=max((r['el_clipping_kwh'] for r in records),default=0.),
        scenario_case_results=runs,nontrivial_clipping_steps=clip_events,
        source_sha256=hashes,
        phase_o_source_trace_sha256=hashlib.sha256(old_trace.read_bytes()).hexdigest() if verify_source else None,
        replay_reconciles_phase_o=bool(verify_source and all(abs(x['clip_reproduction_error_kwh'])<=1e-10 for x in runs)),
        controller_modified=False,plant_modified=False,solver_tolerances_modified=False,
        correction_authorised=False,gate3_closed=False,
        caveat='Observes executed plant and command; electrical clipping is measured, not assumed solely from power gap. Replay variance must be assessed using original Phase O CSV. Does not diagnose unique internal branch automatically.')
    (out/'gate3_closure_phase_p_verification.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','nontrivial_clipping_steps','scenario_case_results')},indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/gate3_closure_phase_o'))
    p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_p'))
    p.add_argument('--profile',default='evening_peak');p.add_argument('--offset',type=int,default=1200)
    p.add_argument('--hours',type=int,default=24);p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--soc',type=float,default=.5);p.add_argument('--margin-kw',type=float,default=.0001)
    p.add_argument('--time-limit',type=float,default=12.)
    audit(**vars(p.parse_args()))

if __name__=='__main__':main()
