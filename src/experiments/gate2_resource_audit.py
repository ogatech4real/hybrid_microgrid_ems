"""Read-only Gate 2 resource adequacy screening using archived processed inputs.

DO NOT use its scaling scenarios as approved plant capacities or deployment data.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from .common import dataset
from ..utils.config import load_config


def assess(cfg, pv_factors=(0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)):
    d = dataset(cfg)
    dt_h = cfg['project']['timestep_minutes'] / 60.0
    load = d['load_kw'].astype(float)
    basepv = d['pv_kw'].astype(float)
    results=[]
    for factor in pv_factors:
        pv = basepv * factor
        surplus = (pv - load).clip(lower=0.0)
        deficit = (load - pv).clip(lower=0.0)
        results.append(dict(pv_factor=float(factor),rated_pv_kw=float(cfg['pv']['rated_kw']*factor),
            pv_energy_mwh=float(pv.sum()*dt_h/1000.0),load_energy_mwh=float(load.sum()*dt_h/1000.0),
            instantaneous_surplus_mwh=float(surplus.sum()*dt_h/1000.0),
            instantaneous_deficit_mwh=float(deficit.sum()*dt_h/1000.0),
            instantaneous_surplus_intervals_fraction=float((surplus>0).mean()),
            potential_h2_production_upper_kg=float((surplus.sum()*dt_h)*cfg['electrolyzer']['eta']/cfg['hydrogen']['lhv_kwh_per_kg']),
            note='Theoretical upper bound: excludes battery priority, converter min-load, auxiliary consumption, ramp limits and storage capacity.'))
    monthly = pd.DataFrame({'load_mwh':load*dt_h/1000,'pv_mwh':basepv*dt_h/1000}).resample('MS').sum()
    return d, pd.DataFrame(results), monthly


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/paper.yaml');p.add_argument('--out',default='results/gate2_resource_audit')
    args=p.parse_args();cfg=load_config(args.config)
    d,screen,monthly=assess(cfg)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    screen.to_csv(out/'resource_screening.csv',index=False)
    monthly.to_csv(out/'monthly_energy.csv',index_label='datetime_utc')
    status={'case_status':'historical_synthetic_benchmark_only','data_start':str(d.index.min()),'data_end':str(d.index.max()),
      'n_records':len(d),'time_step_h':cfg['project']['timestep_minutes']/60,
      'load_source':'processed community load; raw measurement provenance not established',
      'pv_source':'PVGIS-like processed meteo; irradiance plane and generation-model provenance unresolved',
      'full_calendar_year':False,'validated_remote_community':False,
      'cautions':['PV factors are diagnostic screens, not approved capacities',
                  'PV availability cannot be assumed to equal storable hydrogen energy',
                  'Results depend on installed/fallback PV model']}
    (out/'audit_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print('Gate 2 resource audit: records=',len(d),' outputs=',out)
    print(screen[['rated_pv_kw','pv_energy_mwh','instantaneous_surplus_mwh','instantaneous_deficit_mwh']].to_string(index=False))
if __name__=='__main__':main()
