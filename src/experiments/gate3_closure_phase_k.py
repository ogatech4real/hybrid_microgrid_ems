"""Gate 3 Phase K: independent holdout stress test and reproducibility audit.

The Phase J-selected 0.0001 kW is held fixed, not reselected. Synthetic
load/PV stress modifies actual input trajectories and causal forecasts together;
there is no future-realisation access inside the controller. This is NOT a
production correction or an automatic Gate 3 pass.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
from src.experiments.gate3_closure_phase_i import execute
from src.experiments.gate3_closure_phase_j import assessed_success
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets

DEFAULT_OFFSETS=(1200,3200,5200,7200)
DEFAULT_TARGETS=(0.,2.)
SELECTED_MARGIN_KW=0.0001
# Predeclared, deterministic, not stochastic validation. Preserve non-negativity.
STRESSES={'nominal':(1.,1.),'load_plus_5pct':(1.05,1.),
          'pv_minus_5pct':(1.,.95),'combined_5pct':(1.05,.95)}
EVIDENCE_FILES=('src/controllers/milp_deterministic.py',
                'src/sim/microgrid_simulator.py',
                'src/experiments/gate3_closure_phase_i.py',
                'src/experiments/gate3_closure_phase_j.py',
                'src/experiments/gate3_closure_phase_k.py')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate(offsets,targets,hours,horizon,margin):
    if len(set(offsets))!=len(offsets) or not offsets or min(offsets)<24:
        raise ValueError('Unique offsets >= 24 required for causal forecasting')
    if len(set(targets))!=len(targets) or not targets or min(targets)<0:
        raise ValueError('Distinct nonnegative H2 targets required')
    if not 0<hours or not 0<horizon or margin!=SELECTED_MARGIN_KW:
        raise ValueError('Positive durations and fixed Phase J margin required')

def stress_trajectories(loads,pvs,load_scale,pv_scale):
    if load_scale<=0 or pv_scale<0: raise ValueError('Invalid stress scales')
    l=np.asarray(loads,dtype=float)*load_scale
    p=np.asarray(pvs,dtype=float)*pv_scale
    if np.any(~np.isfinite(l)) or np.any(~np.isfinite(p)) or np.any(l<0) or np.any(p<0):
        raise ValueError('Invalid trajectories')
    return l,p

def audit(*,plant='P4',profile='evening_peak',offsets=DEFAULT_OFFSETS,
          targets=DEFAULT_TARGETS,hours=24,horizon=12,soc=.5,
          soc_slack=.005,h2_slack=.25,margin_kw=SELECTED_MARGIN_KW,
          time_limit=12.,out=Path('results/gate3_closure_phase_k')):
    offsets=tuple(int(x) for x in offsets);targets=tuple(float(x) for x in targets)
    validate(offsets,targets,hours,horizon,margin_kw)
    if plant!='P4' or time_limit<=0:raise ValueError('P4 and positive time limit required')
    prm,_=build_case(plant);_,loads,pvs=load_case(profile=profile)
    if any(o+hours>len(loads) for o in offsets):raise ValueError('Out-of-range offset')
    bands={t:validate_targets(soc,t,prm,soc_slack,h2_slack) for t in targets}
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[];trace=[]
    for stress,(ls,ps) in STRESSES.items():
        sl,sp=stress_trajectories(loads,pvs,ls,ps)
        for target in targets:
            for offset in offsets:
                r,records=execute(prm=prm,loads=sl,pvs=sp,offset=offset,hours=hours,
                    horizon=horizon,band=bands[target],margin_kw=margin_kw,time_limit=time_limit)
                row={'stress':stress,'load_scale':ls,'pv_scale':ps,'h2_target_kg':target,
                     'offset':offset,'hours':hours,**r}
                row['strict_pass']=bool(assessed_success(row))
                rows.append(row)
                trace.extend({'stress':stress,'h2_target_kg':target,'offset':offset,**q} for q in records)
    df=pd.DataFrame(rows)
    df.to_csv(out/'holdout_stress_windows.csv',index=False)
    pd.DataFrame(trace).to_csv(out/'holdout_dispatch_trace.csv',index=False)
    totals=[]
    for name in STRESSES:
        ss=df[df.stress==name]
        totals.append({'stress':name,'cases':len(ss),'strict_pass':int(ss.strict_pass.sum()),
                       'nonpass':int((~ss.strict_pass).sum()),
                       'all_strict_pass':bool(ss.strict_pass.all())})
    pd.DataFrame(totals).to_csv(out/'stress_summary.csv',index=False)
    # Freeze fingerprints from installed repository, not the ZIP package.
    hashes={x:sha(x) if Path(x).is_file() else None for x in EVIDENCE_FILES}
    result={'status':'GATE3_PHASE_K_HOLDOUT_FREEZE_AUDIT',
      'plant':plant,'profile':profile,'selected_margin_kw_from_phase_j':margin_kw,
      'selected_margin_reoptimised':False,'offsets':offsets,'h2_targets_kg':targets,
      'hours':hours,'horizon':horizon,'soc_target':soc,'soc_slack':soc_slack,
      'h2_slack_kg':h2_slack,'stress_definitions':STRESSES,
      'total_cases':len(df),'strict_pass_cases':int(df.strict_pass.sum()),
      'all_strict_pass':bool(df.strict_pass.all()),'results_by_stress':totals,
      'source_sha256':hashes,'python_version':sys.version.split()[0],
      'platform':platform.platform(),'numpy_version':np.__version__,
      'pandas_version':pd.__version__,
      'controller_modified':False,'plant_modified':False,
      'hard_terminal_constraints_relaxed':False,'solver_tolerances_modified':False,
      'causal_controller_uses_future_realisation':False,
      'gate3_closed':False,'production_qualified':False,'fuel_savings_claim_admissible':False,
      'decision':'HOLD_FOR_REVIEW' if df.strict_pass.all() else 'STRESS_FAILURE_REQUIRES_REVIEW',
      'limitations':'Deterministic synthetic P4 holdout only; same case family. Fixed stress scaling is not a calibrated forecasting-error distribution. Hard terminal-band satisfaction is not exact setpoint matching. No operational certification.'}
    (out/'gate3_closure_phase_k_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','results_by_stress')},indent=2))
    print(pd.DataFrame(totals).to_string(index=False))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plant',default='P4');p.add_argument('--profile',default='evening_peak')
    p.add_argument('--offsets',type=int,nargs='+',default=list(DEFAULT_OFFSETS))
    p.add_argument('--targets',type=float,nargs='+',default=list(DEFAULT_TARGETS))
    p.add_argument('--hours',type=int,default=24);p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--soc',type=float,default=.5);p.add_argument('--soc-slack',type=float,default=.005)
    p.add_argument('--h2-slack',type=float,default=.25)
    p.add_argument('--margin-kw',type=float,default=SELECTED_MARGIN_KW)
    p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_k'))
    audit(**vars(p.parse_args()))
if __name__=='__main__':main()
