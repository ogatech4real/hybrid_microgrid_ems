"""Gate 3 Phase J: predeclared multi-window, multi-margin correction qualification.

Experimental only. Deterministic, causal forecasts; genuine plant load/PV are unchanged.
No production model/solver/plant mutation, no retrospective oracle for dispatch.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
from src.experiments.gate3_closure_phase_i import execute
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets

DEFAULT_OFFSETS=(1000,2496,4000,6000)
DEFAULT_MARGINS=(0.,0.0001,0.001,0.01)
DEFAULT_TARGETS=(0.,2.)
# Prespecified acceptance: all requested windows, each target; no engineering shed
# above 1e-7 kWh per window; no partial trials, strict reserve bands, zero clipping
# above 1e-7 kWh. Any untested claims are forbidden.
RELIABILITY_TOL_KWH=1e-7
CLIPPING_TOL_KWH=1e-7

def validate_matrix(offsets,margins,h2_targets,hours,horizon):
    if hours<=0 or horizon<=0: raise ValueError('Durations must be positive')
    if len(offsets)<3 or len(set(offsets))!=len(offsets):raise ValueError('At least 3 distinct offsets')
    if any(x<24 for x in offsets):raise ValueError('Offsets require causal history')
    if len(margins)<3 or sorted(set(margins))!=list(margins) or margins[0]!=0 or any(not (0<=x<=1) for x in margins):
        raise ValueError('Margins must be increasing, distinct, start at 0, and <=1 kW')
    if len(h2_targets)<2 or len(set(h2_targets))!=len(h2_targets) or any(x<0 for x in h2_targets):
        raise ValueError('At least two distinct nonnegative H2 targets')

def assessed_success(row):
    return (row['status']=='COMPLETE' and row['completed_steps']==row['hours']
            and bool(row['joint_reserve_met'])
            and row['engineering_unserved_kwh']<=RELIABILITY_TOL_KWH
            and row['el_clipping_kwh']<=CLIPPING_TOL_KWH)

def audit(*,plant='P4',profile='evening_peak',offsets=DEFAULT_OFFSETS, margins=DEFAULT_MARGINS,
          h2_targets=DEFAULT_TARGETS,hours=24,horizon=12,soc=.5,soc_slack=.005,h2_slack=.25,
          time_limit=12.,out=Path('results/gate3_closure_phase_j')):
    offsets=tuple(int(x) for x in offsets);margins=tuple(float(x) for x in margins)
    h2_targets=tuple(float(x) for x in h2_targets)
    validate_matrix(offsets,margins,h2_targets,hours,horizon)
    if plant!='P4' or time_limit<=0:raise ValueError('P4 and positive time limit required')
    prm,_=build_case(plant);_,loads,pvs=load_case(profile=profile)
    if any(x+hours>len(loads) for x in offsets):raise ValueError('Offset outside dataset')
    bands={target:validate_targets(soc,target,prm,soc_slack,h2_slack) for target in h2_targets}
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[];trace=[]
    for target in h2_targets:
        for offset in offsets:
            for margin in margins:
                result,records=execute(prm=prm,loads=loads,pvs=pvs,offset=offset,hours=hours,
                    horizon=horizon,band=bands[target],margin_kw=margin,time_limit=time_limit)
                row={'target_h2_kg':target,'offset':offset,'margin_kw':margin,'hours':hours,**result}
                row['strict_pass']=assessed_success(row)
                rows.append(row)
                trace.extend({'target_h2_kg':target,'offset':offset,'margin_kw':margin,**r} for r in records)
    summary=pd.DataFrame(rows)
    summary.to_csv(out/'qualification_windows.csv',index=False)
    pd.DataFrame(trace).to_csv(out/'qualification_dispatch_trace.csv',index=False)
    aggregates=[]
    for margin in margins:
        subset=summary[summary.margin_kw==margin]
        passed=int(subset.strict_pass.sum())
        aggregates.append({'margin_kw':margin,'total_windows':len(subset),'strict_pass_windows':passed,
                           'failed_windows':len(subset)-passed,'all_predeclared_windows_pass':passed==len(subset),
                           'total_unserved_kwh_all_rows_diagnostic':float(subset.engineering_unserved_kwh.sum()),
                           'max_clipping_kwh':float(subset.el_clipping_kwh.max())})
    scores=pd.DataFrame(aggregates)
    scores.to_csv(out/'margin_qualification.csv',index=False)
    winners=[r['margin_kw'] for r in aggregates if r['all_predeclared_windows_pass'] and r['margin_kw']>0]
    selected=min(winners) if winners else None
    # A passing finite matrix is only a research-scope result, NEVER production qualification.
    record={'status':'GATE3_CLOSURE_PHASE_J_BOUNDED_CORRECTION_QUALIFICATION',
        'plant':plant,'profile':profile,'offsets':offsets,'margins_kw':margins,'h2_targets_kg':h2_targets,
        'hours':hours,'horizon':horizon,'soc_target':soc,'soc_slack':soc_slack,'h2_slack_kg':h2_slack,
        'strict_reliability_tolerance_kwh':RELIABILITY_TOL_KWH,'strict_el_clipping_tolerance_kwh':CLIPPING_TOL_KWH,
        'selection_rule':'Smallest positive predeclared margin passing every (target, offset) window; no post-hoc selection',
        'selected_margin_kw_for_further_validation_only':selected,'tested_matrix_passes':selected is not None,
        'aggregate_results':aggregates,'controller_modified':False,'plant_modified':False,
        'terminal_constraints_relaxed':False,'solver_tolerances_modified':False,
        'causal_controller_used_realised_future':False,'production_qualified':False,'fuel_claim_admissible':False,
        'limitation':'Synthetic P4 plant; bounded finite case matrix. No robustness or validated fuel-savings claim. Zero-target H2 band may permit positive final inventory.'}
    (out/'gate3_closure_phase_j_verification.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in record.items() if k!='aggregate_results'},indent=2))
    print(scores.to_string(index=False))
    return record

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plant',default='P4');p.add_argument('--profile',default='evening_peak')
    p.add_argument('--offsets',type=int,nargs='+',default=list(DEFAULT_OFFSETS))
    p.add_argument('--margins',type=float,nargs='+',default=list(DEFAULT_MARGINS))
    p.add_argument('--h2-targets',type=float,nargs='+',default=list(DEFAULT_TARGETS))
    p.add_argument('--hours',type=int,default=24);p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--soc',type=float,default=.5);p.add_argument('--soc-slack',type=float,default=.005)
    p.add_argument('--h2-slack',type=float,default=.25);p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_j'))
    audit(**vars(p.parse_args()))
if __name__=='__main__':main()
