"""Gate 3G-E: retrospective comparative accounting, without controller changes.

Only consumes Gate 3G-D recorded trajectories. No fuel-savings certification and
no physical claims. Robustness across operating windows requires new runs.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
from itertools import combinations
import pandas as pd

REQUIRED = ('step_index','timestamp_utc','soc','h2_kg','diesel_fuel_l',
            'p_unserved_kw','p_balance_error_kw','p_pv_curt_kw',
            'bat_throughput_kwh','h2_produced_kg','h2_consumed_kg')

def check(df, label, hours):
    missing=set(REQUIRED)-set(df.columns)
    if missing: raise ValueError(f'{label}: missing {sorted(missing)}')
    if len(df)!=hours: raise ValueError(f'{label}: incomplete trajectory')
    indices=pd.to_numeric(df.step_index,errors='raise').to_numpy()
    if any(not math.isfinite(float(v)) for v in indices) or any(float(v)!=int(v) for v in indices):
        raise ValueError(f'{label}: invalid index')
    if any(int(indices[i+1])-int(indices[i])!=1 for i in range(len(indices)-1)):
        raise ValueError(f'{label}: non-contiguous indices')
    timestamps=pd.to_datetime(df.timestamp_utc,utc=True,errors='raise')
    if timestamps.duplicated().any() or not timestamps.is_monotonic_increasing:
        raise ValueError(f'{label}: timestamps not contiguous/ordered')
    for field in REQUIRED[2:]:
        a=pd.to_numeric(df[field],errors='raise')
        if not a.map(math.isfinite).all(): raise ValueError(f'{label}: invalid {field}')
    nonnegative=('h2_kg','diesel_fuel_l','p_unserved_kw','p_pv_curt_kw',
                 'bat_throughput_kwh','h2_produced_kg','h2_consumed_kg')
    if any((df[c].astype(float)<-1e-6).any() for c in nonnegative):
        raise ValueError(f'{label}: negative ledger entries')
    if float(df.p_balance_error_kw.abs().max())>1e-6:
        raise ValueError(f'{label}: nonzero energy balance residual')
    return df

def metrics(df, name, target_soc, target_h2, soc_slack, h2_slack, dt_h=1.0):
    soc=float(df.soc.iloc[-1]); h2=float(df.h2_kg.iloc[-1])
    zero_shed=bool((df.p_unserved_kw.astype(float)*dt_h).sum()<=0.001)
    bmatch=bool(abs(soc-target_soc)<=soc_slack+1e-7)
    hmatch=bool(max(0,target_h2-h2)<=h2_slack+1e-7 and h2<=target_h2+h2_slack+1e-7)
    # An H2 target of zero has physically truncated lower band.
    return dict(controller=name,terminal_soc=soc,terminal_h2_kg=h2,
        target_soc=target_soc,target_h2_kg=target_h2,
        battery_target_met=bmatch,hydrogen_target_met=hmatch,joint_target_met=bmatch and hmatch,
        engineering_zero_shed=zero_shed,raw_unserved_kwh=float(df.p_unserved_kw.sum()*dt_h),
        generic_fuel_l_DIAGNOSTIC_ONLY=float(df.diesel_fuel_l.sum()),
        battery_throughput_kwh=float(df.bat_throughput_kwh.sum()),
        pv_curtailment_kwh=float(df.p_pv_curt_kw.sum()*dt_h),
        hydrogen_produced_kg=float(df.h2_produced_kg.sum()),
        hydrogen_consumed_kg=float(df.h2_consumed_kg.sum()),
        max_balance_residual_kw=float(df.p_balance_error_kw.abs().max()))

def analyse(source, out, *, battery_capacity_kwh=400., soc_pair_tolerance_kwh=4.,
            hydrogen_pair_tolerance_kg=1., dt_h=1.):
    source=Path(source);out=Path(out)
    doc=json.loads((source/'gate3gd_verification.json').read_text(encoding='utf-8'))
    hours=int(doc['hours']); base=pd.read_csv(source/'unchanged_baselines'/'dispatch_all.csv')
    data={}
    for name,g in base.groupby('controller'):
        data[str(name)]=check(g.sort_values('step_index').reset_index(drop=True),name,hours)
    reports=doc['experimental_runs']
    if not reports: raise ValueError('No experiments')
    records=[];pairs=[]
    for r in reports:
        if r['status']!='COMPLETE' or r['completed_steps']!=hours:
            records.append({'variant':str(r.get('target_h2_kg')),'status':'INCOMPLETE_EXCLUDED'})
            continue
        soc=float(r['target_soc']);h2=float(r['target_h2_kg'])
        key=f'soc_{soc:.3f}_h2_{h2:.3f}'.replace('.','p')
        exp=check(pd.read_csv(source/f'{key}_dispatch.csv'),key,hours)
        # Exact input series must match for comparison.
        for name,d in data.items():
            for c in ('load_kw','pv_kw'):
                if c not in d or c not in exp or max(abs(d[c].to_numpy()-exp[c].to_numpy()))>1e-8:
                    raise ValueError(f'Input mismatch {name}: {c}')
        all_runs={**data,'milp_reserve_experimental':exp}
        entries={n:metrics(d,n,soc,h2,float(r['soc_slack']),float(r['h2_slack_kg']),dt_h) for n,d in all_runs.items()}
        for item in entries.values():records.append({'variant':key,'status':'AUDITED',**item,
                                                    'validated_fuel_savings_claim_admissible':False})
        for a,b in combinations(entries,2):
            x,y=entries[a],entries[b]
            batdiff=abs(x['terminal_soc']-y['terminal_soc'])*battery_capacity_kwh
            hdiff=abs(x['terminal_h2_kg']-y['terminal_h2_kg'])
            pairs.append(dict(variant=key,controller_a=a,controller_b=b,
                  battery_endpoint_difference_kwh=batdiff,hydrogen_endpoint_difference_kg=hdiff,
                  joint_endpoint_equivalent=batdiff<=soc_pair_tolerance_kwh+1e-7 and hdiff<=hydrogen_pair_tolerance_kg+1e-7,
                  both_target_met=x['joint_target_met'] and y['joint_target_met'],
                  both_zero_shed=x['engineering_zero_shed'] and y['engineering_zero_shed'],
                  generic_fuel_difference_l_DIAGNOSTIC_ONLY=x['generic_fuel_l_DIAGNOSTIC_ONLY']-y['generic_fuel_l_DIAGNOSTIC_ONLY'],
                  validated_fuel_savings_claim_admissible=False))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(out/'controller_accounting.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/'pairwise_comparison.csv',index=False)
    result=dict(status='GATE3GE_RETROSPECTIVE_ACCOUNTING_ONLY',source=str(source),
      completed_experiment_variants=len({r['variant'] for r in records if r['status']=='AUDITED'}),
      comparison_rows=len(pairs),pairwise_terminal_equivalent=sum(int(x['joint_endpoint_equivalent']) for x in pairs),
      validated_fuel_savings_claim_admissible=False,
      robustness_across_windows_evaluated=False,forecast_error_perturbations_evaluated=False,
      limitations='Single 12-hour synthetic episode; generic fuel coefficients unvalidated. H2 losses and physical battery degradation not independently estimated. Controller modes are not all reserve-enforcing. Pairwise endpoint equivalence is not experimental validation.')
    (out/'gate3ge_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/gate3gd_reserve'))
    p.add_argument('--out',type=Path,default=Path('results/gate3ge_audit'))
    x=p.parse_args();print(json.dumps(analyse(x.source,x.out),indent=2))
if __name__=='__main__':main()
