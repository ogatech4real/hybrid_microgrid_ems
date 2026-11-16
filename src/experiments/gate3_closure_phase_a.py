"""Gate 3 closure Phase A: non-invasive source/evidence and horizon-semantics audit.

No optimiser calls, no controller writes, no acceptance/savings claims.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path

EVIDENCE = (
    ('G0','G0_Research_Specification.md','research charter'),
    ('G0','G0_Acceptance_Register.md','open acceptance items'),
    ('G0','G0_Novelty_Matrix.md','literature differentiation status'),
    ('G0','gate0_evidence.json','historical evidence'),
    ('G2','results/gate2_community_foundation/data_provenance.json','community case lineage'),
    ('G3','src/controllers/milp_deterministic.py','deterministic MILP source'),
    ('G3','src/experiments/gate3gd_reserve.py','fixed reserve experimental replay'),
    ('G3','src/experiments/gate3gf_robustness.py','biased forecast diagnostics'),
    ('G3','src/experiments/gate3gg_dispatch_audit.py','executed hourly dispatch audit'),
    ('G3','results/gate3g_7d_audit/gate3g_verification.json','seven-day inventory comparison'),
    ('G3','results/gate3gd_reserve/gate3gd_verification.json','fixed reserve screen'),
    ('G3','results/gate3gf_three_windows/gate3gf_verification.json','multi-window stress screen'),
    ('G3','results/gate3gg_three_windows/gate3gg_verification.json','multi-window dispatch summary'),
    ('G3','results/gate3gg_three_windows/hourly_dispatch_trace.csv','hourly dispatch evidence'),
)

def digest(p:Path)->str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def inventory(root:Path):
    rows=[]
    for gate,relative,role in EVIDENCE:
        p=root/relative
        rows.append(dict(gate=gate,path=relative,role=role,exists=p.is_file(),
                         size_bytes=p.stat().st_size if p.is_file() else None,
                         sha256=digest(p) if p.is_file() else None))
    return rows

def horizon_schedule(hours:int,horizon:int):
    if not isinstance(hours,int) or not isinstance(horizon,int) or hours<=0 or horizon<=0:
        raise ValueError('hours and horizon must be positive integers')
    return [dict(hour=i,planning_steps=min(horizon,hours-i),
                 optimisation_endpoint_hour=i+min(horizon,hours-i),
                 evaluation_endpoint_hour=hours,
                 prematurely_enforced=(i+min(horizon,hours-i)<hours)) for i in range(hours)]

def implementation_signature(path:Path):
    """Inspect AST for the specific audited implementation; fail closed if code changed."""
    tree=ast.parse(path.read_text(encoding='utf-8'))
    f=next((n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='replay_variant'),None)
    if f is None: return False
    assignments=[n for n in ast.walk(f) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='n' for t in n.targets)]
    horizon_pattern=any(ast.unparse(a.value).replace(' ','') in ('min(horizon,offset+hours-t)','min(horizon,remaining)') for a in assignments)
    guarded_calls=[n for n in ast.walk(f) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='solve_guarded']
    forecast_calls=[n for n in ast.walk(f) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='causal_forecast']
    uses_n=bool(guarded_calls and any(isinstance(x,ast.Name) and x.id=='n' for c in forecast_calls for x in ast.walk(c)))
    return bool(horizon_pattern and uses_n)

def audit(root:Path,hours:int,horizon:int):
    root=Path(root)
    if not (root/'G0_Research_Specification.md').is_file():
        raise FileNotFoundError('Run from repository root (G0_Research_Specification.md required)')
    source=root/'src/experiments/gate3gd_reserve.py'
    if not source.is_file():raise FileNotFoundError(source)
    signature=implementation_signature(source)
    schedule=horizon_schedule(hours,horizon)
    premature=[x for x in schedule if x['prematurely_enforced']]
    corrected='enforce_terminal=remaining<=horizon' in source.read_text(encoding='utf-8').replace(' ','')
    return {'status':'GATE3_CLOSURE_PHASE_A_DIAGNOSTIC_ONLY',
            'reserve_policy_corrected_since_phase_a':corrected,
            'repo_source_sha256':digest(source),'implementation_signature_recognised':signature,
            'requested_hours':hours,'requested_horizon':horizon,
            'premature_constraint_steps_if_existing_policy_used':len(premature) if signature else None,
            'finding':('CORRECTED: interim endpoints are no longer given the evaluation-endpoint band' if corrected else ('EXPOSED: hard reserve constraints are placed on interim optimisation endpoints' if premature else 'No premature endpoint for these settings')) if signature else 'UNVERIFIED: implementation changed; manually re-audit source',
            'evidence':inventory(root),
            'saved_result_provenance':'Existence and hash only; this script does not validate historical KPI correctness',
            'controller_modified':False,'validated_fuel_savings_claim_admissible':False,
            'recommended_next_decision':'Select and specify reserve semantics before editing the controller; no automatic constraint relaxation.'},schedule

def run(root:Path,out:Path,hours=24,horizon=12):
    report,schedule=audit(root,hours,horizon)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/'gate3_closure_phase_a_verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    for name,rows in [('evidence_inventory.csv',report['evidence']),('horizon_semantics.csv',schedule)]:
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--hours',type=int,default=24)
    parser.add_argument('--horizon',type=int,default=12)
    parser.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_a'))
    report=run(**vars(parser.parse_args()))
    print(json.dumps({k:v for k,v in report.items() if k!='evidence'},indent=2))
if __name__=='__main__':main()
