"""Gate 3 Phase S: independent, read-only evidence integrity and closure readiness audit.
Does not execute optimisers, alter original data, or automatically close Gate 3.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math
from collections import Counter,defaultdict
from pathlib import Path

EXPECTED_OFFSETS=(1200,3200,5200,7200)
EXPECTED_TARGETS=(0.,2.)
EXPECTED_STRESSES=('nominal','load_plus_5pct','pv_minus_5pct','combined_5pct')
POLICIES=('unchanged','shadow_fc_el_certified')
CASE_FIELDS=('stress','target_h2_kg','offset','policy')
KNOWN_FC=('load_plus_5pct',5200)
TOL=1e-9

def read_csv(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    if not rows:raise ValueError('Empty CSV: '+str(path))
    return rows

def num(v):
    x=float(v)
    if not math.isfinite(x):raise ValueError('Nonfinite numeric cell: '+str(v))
    return x

def flag(v):
    if isinstance(v,bool):return v
    if v not in ('True','False'):raise ValueError('Invalid boolean: '+str(v))
    return v=='True'

def key(row):return (row['stress'],num(row['target_h2_kg']),int(row['offset']),row['policy'])
def pkey(row):return (row['stress'],num(row['target_h2_kg']),int(row['offset']))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def audit(source=Path('results/gate3_closure_phase_r'),out=Path('results/gate3_closure_phase_s'),repo=Path('.')):
    source=Path(source);out=Path(out);repo=Path(repo)
    paths={name:source/name for name in ('gate3_closure_phase_r_verification.json','certified_cases.csv','certified_dispatch_trace.csv','certified_paired_admissibility.csv')}
    for n,p in paths.items():
        if not p.is_file():raise FileNotFoundError(str(p))
    rpt=json.loads(paths['gate3_closure_phase_r_verification.json'].read_text(encoding='utf-8'))
    cases=read_csv(paths['certified_cases.csv']);traces=read_csv(paths['certified_dispatch_trace.csv']);pairs=read_csv(paths['certified_paired_admissibility.csv'])
    findings=[];details=[]
    def check(label,condition,detail=''):
        ok=bool(condition);findings.append(dict(check=label,passed=ok,detail=str(detail)));return ok
    expected={(s,t,o,p) for s in EXPECTED_STRESSES for t in EXPECTED_TARGETS for o in EXPECTED_OFFSETS for p in POLICIES}
    got=[key(x) for x in cases];check('exact_64_case_matrix',len(got)==64 and set(got)==expected and len(set(got))==64,str(len(got)))
    bykey={key(x):x for x in cases}
    check('source_status_and_frozen_bounds',rpt.get('status')=='GATE3_PHASE_R_SHADOW_COMMAND_CERTIFICATION' and num(rpt['margin_kw'])==.0001 and num(rpt['off_el_bound_kw'])==1e-5)
    case_counts=Counter(x['policy'] for x in cases)
    check('policy_counts',case_counts==Counter({'unchanged':32,'shadow_fc_el_certified':32}),str(dict(case_counts)))
    strict=Counter();cleaned=0;max_clean=0.;fail_shadow=[];terminal_ok=True;reliability_ok=True
    for x in cases:
        k=key(x);ok=flag(x['strict_pass']);strict[k[3]]+=int(ok)
        if k[3]==POLICIES[1]:
            cleaned+=int(x['cleaned_off_el_steps']);max_clean=max(max_clean,num(x['max_removed_off_el_kw']))
            if not ok:fail_shadow.append(k)
            if x['status']!='COMPLETE' or int(x['completed_steps'])!=24 or int(x['hours'])!=24 or not flag(x['joint_reserve_met']):terminal_ok=False
            if num(x['engineering_unserved_kwh'])>TOL or num(x['el_clipping_kwh'])>1e-7+TOL:reliability_ok=False
        if ok and (x['status']!='COMPLETE' or int(x['completed_steps'])!=24 or not flag(x['joint_reserve_met'])):
            check('strict_case_status_'+str(k),False)
    check('strict_pass_totals',strict['unchanged']==30 and strict[POLICIES[1]]==32 and rpt['baseline_strict_pass']==30 and rpt['certified_strict_pass']==32 and flag(rpt['certified_all_strict_pass']))
    check('shadow_complete_and_reserve_compliant',terminal_ok)
    check('shadow_reliability_and_clipping_limits',reliability_ok)
    check('cleaning_bounded_and_counts_reconciled',cleaned==int(rpt['cleaned_el_off_steps']) and cleaned==17 and max_clean<=1e-5 and abs(max_clean-num(rpt['max_el_off_residual_removed_kw']))<1e-12)
    check('known_fc_cases_recovered',all(bykey.get(('load_plus_5pct',t,5200,POLICIES[1]),{}).get('strict_pass')=='True' and bykey.get(('load_plus_5pct',t,5200,POLICIES[0]),{}).get('strict_pass')=='False' for t in EXPECTED_TARGETS))
    trace_groups=defaultdict(list)
    for x in traces:trace_groups[key(x)].append(x)
    trace_ok=True;trace_agg_ok=True;trace_steps_ok=True;max_balance=0.;max_state=0.
    for k,x in bykey.items():
        group=trace_groups.get(k,[])
        if len(group)!=int(x['completed_steps']):trace_ok=False
        steps=[int(r['step_index']) for r in group]
        if steps!=list(range(k[2],k[2]+len(steps))):trace_steps_ok=False
        if group:
            cumun=sum(num(r['unserved_kwh']) for r in group)
            cumclip=sum(num(r['el_clipping_kwh']) for r in group)
            if abs(cumun-num(x['engineering_unserved_kwh']))>1e-7 or abs(cumclip-num(x['el_clipping_kwh']))>1e-7:trace_agg_ok=False
            max_balance=max(max_balance,*(abs(num(r['balance_residual_kw'])) for r in group))
            max_state=max(max_state,*(abs(num(r['state_mismatch'])) for r in group))
    check('trace_counts_and_keys',trace_ok and set(trace_groups)==set(bykey) and len(traces)==sum(int(x['completed_steps']) for x in cases),str(len(traces)))
    check('trace_step_sequences',trace_steps_ok)
    check('unserved_and_clipping_reconciled',trace_agg_ok)
    check('electrical_balance_stable',max_balance<1e-6,f'max residual {max_balance:.12g} kW')
    check('model_plant_state_stable',max_state<1e-6,f'max mismatch {max_state:.12g}')
    pk={pkey(x):x for x in pairs};check('paired_matrix',len(pairs)==32 and len(pk)==32 and set(pk)=={k[:3] for k in expected})
    paired_ok=True;both=0
    for k,p in pk.items():
        b=bykey.get(k+(POLICIES[0],));s=bykey.get(k+(POLICIES[1],))
        if b is None or s is None:paired_ok=False;continue
        bp=flag(b['strict_pass']);sp=flag(s['strict_pass']);admissible=bp and sp;both+=int(admissible)
        if (flag(p['unchanged_strict_pass'])!=bp or flag(p['certified_strict_pass'])!=sp or flag(p['both_strict_pass'])!=admissible):paired_ok=False
        v=p['fuel_difference_l_diagnostic_only']
        if admissible:
            if not v or abs(num(v)-(num(b['generic_fuel_l_diagnostic'])-num(s['generic_fuel_l_diagnostic'])))>1e-6:paired_ok=False
        elif v not in ('',None):paired_ok=False
    check('paired_admissibility_and_fuel_reporting',paired_ok and both==30,f'both strictly admissible {both}/32')
    expected_hashes=rpt.get('source_sha256',{});hashes={};hash_match=True;missing=[]
    for rel,expected_hash in expected_hashes.items():
        path=repo/rel
        if not path.is_file():missing.append(rel);hash_match=False
        else:
            digest=sha(path);hashes[rel]=digest
            if digest!=expected_hash:hash_match=False
    check('repo_source_fingerprints',bool(expected_hashes) and hash_match,'missing='+repr(missing))
    check('no_production_or_solver_changes_reported',all(rpt.get(n) is False for n in ('production_controller_modified','plant_modified','solver_tolerances_modified','hard_terminals_relaxed')))
    check('no_unsupported_production_or_fuel_claims',all(rpt.get(n) is False for n in ('gate3_closed','production_qualified','correction_selected_for_production','fuel_savings_claim_admissible')))
    failed=[x for x in findings if not x['passed']]
    # A fully passing review supports a *recommendation* only; formal human acceptance/integration is separate.
    result=dict(status='GATE3_PHASE_S_INDEPENDENT_EVIDENCE_REVIEW',decision=('CONDITIONALLY_READY_FOR_FORMAL_GATE3_REVIEW' if not failed else 'EVIDENCE_REVIEW_FAILED'),
       checks=len(findings),checks_passed=len(findings)-len(failed),checks_failed=len(failed),failed_checks=failed,
       case_count=len(cases),trace_count=len(traces),paired_count=len(pairs),strict_pass_by_policy=dict(strict),
       both_strict_pair_count=both,shadow_failed_cases=fail_shadow,max_balance_residual_kw=max_balance,max_state_mismatch=max_state,
       cleaned_off_el_steps=cleaned,maximum_removed_el_off_kw=max_clean,source_sha256_actual=hashes,
       evidence_sha256={n:sha(p) for n,p in paths.items()},formal_gate3_closed=False,production_qualified=False,
       gate4_authorised=False,fuel_savings_claim_admissible=False,
       limitations=['Existing Phase R output only; no new solver run or independent physical experiment',
       'Strict-case label recomputed only from recorded invariants; does not substitute for a full model replay',
       'Command cleaning leaves the MILP primal unchanged; boundedness and safety require integration tests',
       '30/32 paired runs meet strict admissibility; no general fuel-economy claim',
       'Formal Gate 3 closure and production adoption require explicit review and follow-on change control'])
    out.mkdir(parents=True,exist_ok=True)
    with (out/'phase_s_integrity_checks.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['check','passed','detail']);w.writeheader();w.writerows(findings)
    (out/'gate3_closure_phase_s_verification.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (out/'gate3_closure_review.md').write_text(
       '# Gate 3 Phase S — independent evidence review\n\n'+
       f"**Decision:** {result['decision']}  \n**Checks:** {len(findings)-len(failed)}/{len(findings)}  \n"+
       f"**Baseline:** {strict['unchanged']}/32  \n**Shadow:** {strict[POLICIES[1]]}/32  \n"+
       f'**Strictly admissible pairs:** {both}/32  \n**Formal Gate 3 closure:** No.\n\n'+
       '## Outstanding limitations\n'+''.join('- '+z+'\n' for z in result['limitations'])+'\n'+
       '## Failed integrity checks\n'+(''.join('- '+z['check']+': '+z['detail']+'\n' for z in failed) if failed else 'None.\n'),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','decision','checks','checks_passed','checks_failed','case_count','trace_count','strict_pass_by_policy','both_strict_pair_count','formal_gate3_closed')},indent=2))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/gate3_closure_phase_r'))
    p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_s'))
    p.add_argument('--repo',type=Path,default=Path('.'))
    args=p.parse_args();audit(**vars(args))
if __name__=='__main__':main()
