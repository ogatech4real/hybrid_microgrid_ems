"""Phase V: read-only Gate 3 research closure dossier. No production changes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_csv(p):
    with Path(p).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def yes(v):
    return v is True or str(v).strip().lower() == 'true'


def audit(source, out):
    src, dest = Path(source), Path(out)
    dest.mkdir(parents=True, exist_ok=True)
    labels = ('r', 's', 't', 'u')
    reports = {x: json.loads((src / ('gate3_closure_phase_' + x + '_verification.json')).read_text(encoding='utf-8')) for x in labels}
    rows = load_csv(src / 'phase_u_integrated_cases.csv')
    checks = load_csv(src / 'phase_u_integrity_checks.csv')
    trace = load_csv(src / 'phase_u_integrated_dispatch_trace.csv')
    expected = {(s, o, h) for s in ('nominal','load_plus_5pct','pv_minus_5pct','combined_5pct') for o in ('1200','3200','5200','7200') for h in ('0.0','2.0')}
    actual = [(r['stress'],r['offset'],r['target_h2_kg']) for r in rows]
    keys = [(r['stress'],r['offset'],r['target_h2_kg']) for r in checks]
    evidence = src / 'certified_cases.csv'
    verified = {
        'phase_r_shadow_32_of_32': reports['r']['certified_strict_pass']==32 and yes(reports['r']['certified_all_strict_pass']),
        'phase_s_18_checks_passed': reports['s']['checks']==18 and reports['s']['checks_passed']==18 and reports['s']['checks_failed']==0,
        'phase_t_four_known_passed': reports['t']['known_cases']==4 and reports['t']['known_strict_pass']==4 and yes(reports['t']['replay_matches_phase_r']),
        'phase_u_32_reproduced': reports['u']['case_count']==32 and reports['u']['strict_pass_count']==32 and reports['u']['replay_match_count']==32 and yes(reports['u']['integrity_all_pass']),
        'full_holdout_grid_no_duplicate': len(actual)==32 and set(actual)==expected,
        'all_strict_and_complete': all(yes(r['strict_pass']) and r['status']=='COMPLETE' and int(r['completed_steps'])==24 for r in rows),
        'all_reserves_met': all(yes(r['joint_reserve_met']) for r in rows),
        'zero_unserved_and_clipping': all(float(r['engineering_unserved_kwh'])==0 and float(r['el_clipping_kwh'])==0 for r in rows),
        'all_replay_matches': all(yes(r['replay_matches_phase_r']) for r in rows),
        'trace_count_768': len(trace)==768 and reports['u']['trace_count']==768,
        'case_integrity_checks': len(keys)==32 and set(keys)==expected and all(yes(r['trace_steps_match']) and yes(r['trace_unserved_match']) and yes(r['trace_clip_match']) for r in checks),
        'frozen_reference_fingerprint': evidence.exists() and sha256(evidence)==reports['u']['frozen_phase_r_cases_sha256']==reports['s']['evidence_sha256']['certified_cases.csv'],
        'production_and_plant_unchanged': not any(yes(reports[x].get(k,False)) for x in labels for k in ('production_controller_modified','production_wiring_changed','plant_modified','solver_tolerances_modified','hard_terminals_relaxed')),
        'no_prior_gate_authorization': all(not yes(reports[x].get(k,False)) for x in labels for k in ('gate3_closed','formal_gate3_closed','gate4_authorised','production_qualified')),
    }
    ok = all(verified.values())
    hashes={name:sha256(src/name) for name in ['gate3_closure_phase_r_verification.json','gate3_closure_phase_s_verification.json','gate3_closure_phase_t_verification.json','gate3_closure_phase_u_verification.json','certified_cases.csv','phase_u_integrated_cases.csv','phase_u_integrated_dispatch_trace.csv','phase_u_integrity_checks.csv'] if (src/name).exists()}
    result = {'status':'GATE3_PHASE_V_FORMAL_RESEARCH_CLOSURE_REVIEW','decision':'RECOMMEND_RESEARCH_GATE3_CLOSURE' if ok else 'HOLD_GATE3_CLOSURE','checks':len(verified),'checks_passed':sum(verified.values()),'checks_failed':[n for n,v in verified.items() if not v],'case_count':len(rows),'dispatch_transitions':len(trace),'source_evidence_sha256':hashes,'research_gate3_acceptance_recommended':ok,'formal_signoff_recorded':False,'production_activation_authorised':False,'gate4_authorised':False,'fuel_savings_claim_authorised':False,'limitations':['Finite synthetic P4 holdout, not hardware qualification','Raw MILP numerical feasibility residuals remain possible','Opt-in adapter not production-wired','Gate 4 requires separate approved scope and gate authorisation']}
    (dest/'gate3_closure_phase_v_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    with (dest/'phase_v_closure_checks.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['check','pass']);w.writerows((k,v) for k,v in verified.items())
    narrative = f'''# Gate 3 — formal research closure decision record (Phase V)\n\n**Audit decision:** {result['decision']}\n\n**Evidence:** {sum(verified.values())}/{len(verified)} checks; {len(rows)} P4 synthetic holdout cases; {len(trace)} recorded transitions.\n\n## Research acceptance recommendation\n\nThe Phase T opt-in executable-dispatch adapter is recommended for **Gate 3 research acceptance within the tested P4 simulation scope** only when all checks pass. Validated constraints include strict reliability, the documented terminal-reserve band, and clipping limits. This report is a recommendation, **not an authorising signature**.\n\n## Explicit exclusions\n\n- Production dispatch is **not** activated or operationally qualified.\n- Gate 4 is **not** authorised by this report.\n- No general diesel fuel-saving claim is authorised.\n- Raw MILP residuals remain possible; the bounded execution interface needs change control and field validation.\n\n## Change-control authorisations (manual)\n\n- Gate 3 research reviewer / date: ____________________\n- Gate 3 decision: ACCEPT / HOLD ____________________\n- Optional integration change-control ID: ____________________\n- Separate Gate 4 scope approval / date: ____________________\n\n## Evidence provenance\n\nSource hashes and check results are recorded in the verification JSON and CSV.\n'''
    (dest/'gate3_formal_closure_record.md').write_text(narrative,encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_evidence_sha256','limitations')},indent=2))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='results/gate3_closure_phase_v_evidence')
    p.add_argument('--out',default='results/gate3_closure_phase_v')
    audit(**vars(p.parse_args()))

if __name__=='__main__':main()
