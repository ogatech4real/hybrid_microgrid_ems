"""Continuous-state, contiguous replay without arbitrary evaluation terminal constraints.

Controller state is passed between adjacent chunks; no future measurements beyond
past-only causal forecasts. Chunks are an output/storage convenience, not a new
plant operating period. No cyclic fuel-savings claims are made.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from src.experiments.gate3c_comparison import compare, CONTROLLERS
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3e_accounting import joint_inventory


def run(*, plant='P4',profile='evening_peak',offset=24*104,hours=48,
        chunk_hours=24,horizon=12,controllers=CONTROLLERS,
        time_limit=12.,out=Path('results/gate3f_continuous')):
    if hours<1 or chunk_hours<1 or horizon<1 or offset<24 or offset+hours>8760:
        raise ValueError('Invalid continuous-window arguments')
    if not controllers or len(set(controllers))!=len(controllers) or set(controllers)-set(CONTROLLERS):
        raise ValueError('Invalid controller selection')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    starting={c:build_case(plant)[1] for c in controllers}
    states=starting.copy()
    chunk_summaries=[]; all_dispatch=[]
    for pos in range(offset,offset+hours,chunk_hours):
        n=min(chunk_hours,offset+hours-pos)
        # The chunk is NOT a physical endpoint: no hard terminal target is used.
        destination=out/'chunks'/f'{pos:04d}_{pos+n:04d}'
        result=compare(plant=plant,profile=profile,offset=pos,steps=n,
            horizon=horizon,controllers=controllers,time_limit=time_limit,
            terminal_policy='diagnostic',initial_states=states,
            return_final_states=True,out=destination)
        states=result['_final_states']
        chunk_summaries.extend({'start_index':pos,'end_exclusive':pos+n,**x} for x in result['results'])
        all_dispatch.append(pd.read_csv(destination/'dispatch_all.csv'))
    dispatch=pd.concat(all_dispatch,ignore_index=True)
    dispatch.to_csv(out/'continuous_dispatch.csv',index=False)
    totals=[]
    for controller in controllers:
        prm,_=build_case(plant)
        d=dispatch.loc[dispatch.controller==controller]
        j=joint_inventory(starting[controller],states[controller],prm)
        losses=d.p_unserved_kw.to_numpy(float)*prm.dt_h
        tol_event=(d.p_unserved_kw.to_numpy(float)>0.001)&(losses>0.001)
        totals.append({'controller':controller,'plant':plant,'offset':offset,'hours':hours,
            'fuel_l_generic_NOT_VALIDATED':float(d.diesel_fuel_l.sum()),
            'engineering_unserved_kwh':float(losses[tol_event].sum()),
            'raw_unserved_kwh':float(losses.sum()),
            'fallback_count':int(d.fallback.astype(str).str.lower().eq('true').sum()),
            **{'joint_'+k:v for k,v in j.items()}})
    pd.DataFrame(totals).to_csv(out/'continuous_summary.csv',index=False)
    pd.DataFrame(chunk_summaries).to_csv(out/'chunk_diagnostic_summary.csv',index=False)
    report={'status':'DIAGNOSTIC_ONLY','plant':plant,'profile':profile,'offset':offset,
        'hours':hours,'chunk_hours':chunk_hours,'horizon':horizon,
        'controllers':list(controllers),'no_storage_resets_between_chunks':True,
        'terminal_policy':'diagnostic (no artificial chunk end target)',
        'strict_fuel_savings_claim_admissible':False,
        'reason':'Different actual final battery and/or hydrogen inventories; unvalidated synthetic case',
        'runs':totals,'warning':'Contiguous multi-day study, not full-year performance or observed plant validation'}
    (out/'continuous_verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plant',choices=('P2','P3','P4'),default='P4')
    p.add_argument('--profile',choices=('flat','evening_peak','dual_peak'),default='evening_peak')
    p.add_argument('--offset',type=int,default=24*104)
    p.add_argument('--hours',type=int,default=48)
    p.add_argument('--chunk-hours',type=int,default=24)
    p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--controllers',nargs='+',choices=CONTROLLERS,default=list(CONTROLLERS))
    p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--out',type=Path,default=Path('results/gate3f_continuous'))
    a=p.parse_args()
    print(json.dumps(run(**vars(a)),indent=2))
if __name__=='__main__':main()
