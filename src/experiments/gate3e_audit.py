"""Retrospective joint-storage forensic audit; does not modify controller decisions."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd

REQUIRED={'controller','battery_delta_kwh','hydrogen_delta_kg','fuel_l_generic_NOT_VALIDATED','engineering_unserved_kwh'}

def audit(folder:Path,out:Path|None=None):
    folder=Path(folder)
    candidate=folder/'seasonal_controller_summary.csv'
    if not candidate.exists():candidate=folder/'controller_summary.csv'
    df=pd.read_csv(candidate)
    if not REQUIRED.issubset(df.columns):raise ValueError(f'Missing required columns: {sorted(REQUIRED-set(df.columns))}')
    if df[list(REQUIRED-{'controller'})].isna().any().any():raise ValueError('Nonfinite audit values')
    selection=['window','controller'] if 'window' in df.columns else ['controller']
    selection+=['battery_delta_kwh','hydrogen_delta_kg','fuel_l_generic_NOT_VALIDATED','engineering_unserved_kwh']
    selection += [k for k in ('joint_joint_terminal_matched','hard_terminal_relaxations','oracle_diagnostic_tests','oracle_hard_target_feasible','oracle_hard_target_failed') if k in df]
    result=df[selection].copy()
    result['admissibility_note']='Terminal equality requires independent battery and hydrogen matching plus comparable reliability; fuel remains unvalidated.'
    output=Path(out) if out is not None else folder/'gate3e_forensic_audit.csv'
    output.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(output,index=False)
    return {'rows':len(result),'path':str(output),'controller_counts':{str(k):int(v) for k,v in df['controller'].value_counts().items()},'status':'DIAGNOSTIC_NOT_A_FUEL_SAVINGS_CLAIM'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path)
    a=ap.parse_args();print(json.dumps(audit(a.input,a.out),indent=2))
if __name__=='__main__':main()
