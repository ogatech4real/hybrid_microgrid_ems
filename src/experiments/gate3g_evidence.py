"""Gate 3G-A: fail-closed evidence audit of unmodified Gate 3F continuous runs.

No optimisation, retroactive recharging, or synthetic fuel conversions occur here.
An admissible *generic-fuel comparison* is NOT a validated fuel-savings claim.
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
from pathlib import Path
import pandas as pd

EXPECTED = ('rule_based', 'legacy_heuristic', 'milp_causal')
REQUIRED = {'controller', 'step_index', 'fallback', 'hard_terminal_relaxed',
            'p_balance_error_kw', 'p_unserved_kw', 'diesel_fuel_l'}

def audit(source: Path, output: Path, *, battery_tol_kwh=4.0, h2_tol_kg=1.0,
          reliability_tol_kwh=0.001, balance_tol_kw=1e-6):
    source, output = Path(source), Path(output)
    for value in (battery_tol_kwh, h2_tol_kg, reliability_tol_kwh, balance_tol_kw):
        if not math.isfinite(value) or value < 0:
            raise ValueError('Tolerances must be finite and nonnegative')
    meta = json.loads((source/'continuous_verification.json').read_text(encoding='utf-8'))
    df = pd.read_csv(source/'continuous_dispatch.csv')
    missing=REQUIRED-set(df.columns)
    if missing: raise ValueError(f'Missing dispatch fields: {sorted(missing)}')
    runs=meta['runs']
    names=[r['controller'] for r in runs]
    if len(names)!=len(set(names)) or set(names)!=set(df.controller.unique()):
        raise ValueError('Controller mismatch or duplicates')
    if not names or not set(names).issubset(EXPECTED):
        raise ValueError('Invalid controllers')
    if not (meta.get('no_storage_resets_between_chunks') and meta.get('terminal_policy')=='diagnostic (no artificial chunk end target)'):
        raise ValueError('Not a qualifying continuous diagnostic source')
    count=int(meta['hours']); offset=int(meta['offset'])
    if count<=0:raise ValueError('Invalid hours')
    quality={}
    for r in runs:
        name=r['controller']; d=df[df.controller==name].sort_values('step_index')
        observed=d.step_index.astype(int).tolist()
        contiguous=observed==list(range(offset,offset+count))
        def bool_count(col):
            return int(d[col].astype(str).str.strip().str.lower().eq('true').sum())
        fallback=bool_count('fallback')
        relaxation=bool_count('hard_terminal_relaxed')
        max_balance=float(d.p_balance_error_kw.abs().max())
        valid_numeric=bool(d[list({'p_balance_error_kw','p_unserved_kw','diesel_fuel_l'})].apply(lambda s: pd.to_numeric(s, errors='coerce')).notna().all().all())
        positive=bool((d['p_unserved_kw']>=-1e-9).all() and (d['diesel_fuel_l']>=-1e-9).all())
        fuel_agrees=math.isclose(float(d.diesel_fuel_l.sum()),float(r['fuel_l_generic_NOT_VALIDATED']),abs_tol=1e-5,rel_tol=1e-9)
        quality[name]={'contiguous':contiguous,'fallbacks_in_dispatch':fallback,
                       'hard_relaxations_in_dispatch':relaxation,'max_balance_residual_kw':max_balance,
                       'fuel_accounting_agrees':fuel_agrees,'numeric_and_nonnegative':valid_numeric and positive,
                       'quality_pass':bool(contiguous and fallback==0 and relaxation==0 and
                            max_balance<=balance_tol_kw and valid_numeric and positive and fuel_agrees and
                            int(r['fallback_count'])==0)}
    pairs=[]
    for a,b in itertools.combinations(runs,2):
        delta_b=abs(float(a['joint_final_battery_kwh'])-float(b['joint_final_battery_kwh']))
        delta_h=abs(float(a['joint_final_hydrogen_kg'])-float(b['joint_final_hydrogen_kg']))
        delta_loss=abs(float(a['engineering_unserved_kwh'])-float(b['engineering_unserved_kwh']))
        inventory_ok=delta_b<=battery_tol_kwh+1e-9 and delta_h<=h2_tol_kg+1e-9
        reliability_ok=delta_loss<=reliability_tol_kwh+1e-9
        comparable=bool(quality[a['controller']]['quality_pass'] and quality[b['controller']]['quality_pass'] and inventory_ok and reliability_ok)
        pairs.append({'controller_a':a['controller'],'controller_b':b['controller'],
                      'battery_endpoint_difference_kwh':delta_b,'hydrogen_endpoint_difference_kg':delta_h,
                      'engineering_unserved_difference_kwh':delta_loss,
                      'joint_terminal_matched':inventory_ok,'reliability_matched':reliability_ok,
                      'quality_pass_both':quality[a['controller']]['quality_pass'] and quality[b['controller']]['quality_pass'],
                      'generic_fuel_comparison_screen_pass':comparable,
                      'validated_fuel_savings_claim_admissible':False,
                      'generic_fuel_difference_l_DIAGNOSTIC_ONLY':float(a['fuel_l_generic_NOT_VALIDATED'])-float(b['fuel_l_generic_NOT_VALIDATED'])})
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(pairs).to_csv(output/'gate3g_pairwise.csv',index=False)
    result={'status':'GATE3G_A_SCREEN_ONLY','input':str(source),
            'tolerances':{'battery_kwh':battery_tol_kwh,'hydrogen_kg':h2_tol_kg,
                          'engineering_unserved_kwh':reliability_tol_kwh,'balance_kw':balance_tol_kw},
            'quality':quality,'pairs':pairs,
            'all_pairwise_generic_comparisons_pass':bool(pairs and all(p['generic_fuel_comparison_screen_pass'] for p in pairs)),
            'validated_savings_admissible':False,
            'limitation':'Retrospective screen; mismatched endpoints are not adjusted. Synthetic reconstruction and diesel coefficients remain unvalidated. Does not establish target reachability or optimality.'}
    (output/'gate3g_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('results/gate3g_screen'))
    p.add_argument('--battery-tol-kwh',type=float,default=4.)
    p.add_argument('--h2-tol-kg',type=float,default=1.)
    p.add_argument('--reliability-tol-kwh',type=float,default=.001)
    p.add_argument('--balance-tol-kw',type=float,default=1e-6)
    a=p.parse_args()
    print(json.dumps(audit(a.source,a.out,battery_tol_kwh=a.battery_tol_kwh,h2_tol_kg=a.h2_tol_kg,reliability_tol_kwh=a.reliability_tol_kwh,balance_tol_kw=a.balance_tol_kw),indent=2))
if __name__=='__main__':main()
