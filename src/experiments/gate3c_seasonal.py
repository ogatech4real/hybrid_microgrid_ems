"""Predeclared calendar-season windows for reproducible diagnostic comparisons.

Synthetic hourly community load / modelled NSRDB PV. No site performance claims.
Windows are explicitly fixed in advance rather than selected for favourable scores.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from src.experiments.gate3c_comparison import compare, CONTROLLERS

# Non-overlapping periods with historical data before each starting point.
WINDOW_OFFSETS={'winter_january':24*14,'spring_april':24*105,
                'summer_july':24*196,'autumn_october':24*288,
                'winter_december':24*349}

def run(*,plant='P4',hours=24,horizon=12,profiles=('evening_peak',),
        controllers=CONTROLLERS,out=Path('results/gate3c_seasonal'),
        time_limit=12.,event_threshold_kw=.001,energy_threshold_kwh=.001,terminal_policy="diagnostic"):
    if hours<1 or hours>24*7 or horizon<1:raise ValueError('Invalid window size')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    summaries=[];windows=[]
    for name,offset in WINDOW_OFFSETS.items():
        for profile in profiles:
            # No cherry-picking: export invalid comparisons as invalid.
            run_dir=out/name/profile
            r=compare(plant=plant,profile=profile,offset=offset,steps=hours,horizon=horizon,
                      time_limit=time_limit,controllers=controllers,out=run_dir,terminal_policy=terminal_policy,
                      event_threshold_kw=event_threshold_kw,energy_threshold_kwh=energy_threshold_kwh)
            windows.append({'window':name,'profile':profile,'offset':offset,
                            'strict_fuel_comparison_admissible':r['strict_fuel_comparison_admissible']})
            for s in r['results']:
                summaries.append({'window':name,**s})
    pd.DataFrame(summaries).to_csv(out/'seasonal_controller_summary.csv',index=False)
    pd.DataFrame(windows).to_csv(out/'seasonal_window_verification.csv',index=False)
    report={'status':'DIAGNOSTIC_ONLY','community':'Shageluk','year':2019,'hours_per_window':hours,
       'horizon':horizon,'terminal_policy':terminal_policy,'windows':list(WINDOW_OFFSETS),'profiles':list(profiles),
       'controllers':list(controllers),'runs':len(summaries),
       'strictly_comparable_windows':sum(x['strict_fuel_comparison_admissible'] for x in windows),
       'caveat':'Synthetic demand, modelled solar, generic diesel curve; unmatched terminal states invalidate fuel claims.'}
    (out/'seasonal_verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plant',choices=('P2','P3','P4'),default='P4')
    p.add_argument('--hours',type=int,default=24)
    p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--profiles',nargs='+',choices=('flat','evening_peak','dual_peak'),default=['evening_peak'])
    p.add_argument('--controllers',nargs='+',choices=CONTROLLERS,default=list(CONTROLLERS))
    p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--terminal-policy',choices=['diagnostic','end_guard','joint_band'],default='diagnostic')
    p.add_argument('--out',type=Path,default=Path('results/gate3c_seasonal'))
    a=p.parse_args()
    print(json.dumps(run(plant=a.plant,hours=a.hours,horizon=a.horizon,profiles=tuple(a.profiles),
        controllers=tuple(a.controllers),terminal_policy=a.terminal_policy,time_limit=a.time_limit,out=a.out),indent=2))
if __name__=='__main__':main()
