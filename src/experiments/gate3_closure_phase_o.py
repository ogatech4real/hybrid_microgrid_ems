"""Gate 3 Phase O: isolated shadow MILP first-step fuel-cell executable commitment guard.

Never edits controller or physical simulator files. A conditional uf[0]=0 row is inserted
into BOTH optimisation stages only when currently available hydrogen cannot sustain
physical minimum FC output. No command clipping, artificial hydrogen, or terminal relaxation.
This is a scoped first-hour guard, NOT a complete general feasibility proof.
"""
from __future__ import annotations
import argparse, hashlib, json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.controllers import milp_deterministic as controller
from src.experiments.gate3_closure_phase_i import planning_inputs
from src.experiments.gate3_closure_phase_j import assessed_success
from src.experiments.gate3_closure_phase_k import STRESSES, stress_trajectories
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets
from src.sim.microgrid_simulator import step

SELECTED_MARGIN_KW=.0001
DEFAULT_OFFSETS=(1200,3200,5200,7200)
DEFAULT_TARGETS=(0.,2.)


def available_fc_kw(state,prm):
    return float(state.h2.m_kg)*prm.fuelcell.eta*prm.hydrogen.lhv_kwh_per_kg/prm.dt_h


@contextmanager
def shadow_fc_min_guard(state,prm,counters):
    """Conditional first-step MILP row. Patch confined to a synchronous single solve.

    Two solve stages share the LP; the row is inserted exactly once, before primary.
    Subsequent steps are checked afresh against measured current state.
    """
    below=available_fc_kw(state,prm)<float(prm.fuelcell.p_kw_min)
    orig=controller._LP.solve
    def guarded(self, objective, time_limit):
        if below and not getattr(self,'_phase_o_fc_guard_applied',False):
            i=self.names.index('uf[0]')
            self.row({i:1.},lo=0.,hi=0.)
            self._phase_o_fc_guard_applied=True
            counters['rows_added']+=1
        return orig(self,objective,time_limit)
    with patch.object(controller._LP,'solve',guarded):
        yield below


def run_case(prm,loads,pvs,offset,hours,horizon,band,time_limit,shadow):
    _,state=build_case('P4')
    trace=[];failure=None;counters={'rows_added':0};guard_hours=0
    for t in range(offset,offset+hours):
        remain=offset+hours-t;n=min(remain,horizon)
        fload,fpv=planning_inputs(loads,pvs,t,n,SELECTED_MARGIN_KW)
        cap=available_fc_kw(state,prm)
        try:
            if shadow:
                with shadow_fc_min_guard(state,prm,counters) as below:
                    guard_hours+=int(below)
                    sol=controller.optimize(state,fload,fpv,prm,time_limit_s=time_limit,**(band if remain<=horizon else {}))
            else:
                sol=controller.optimize(state,fload,fpv,prm,time_limit_s=time_limit,**(band if remain<=horizon else {}))
            if sol.status!='optimal':raise RuntimeError('Uncertified optimisation')
            next_state,ledger=step(state,float(loads[t]),float(pvs[t]),sol.action,prm)
            mismatch=max(abs(next_state.battery.soc-sol.planned[0]['planned_soc']),abs(next_state.h2.m_kg-sol.planned[0]['planned_h2_kg']))
            record={'step_index':t,'fc_cap_kw':cap,'fc_min_kw':prm.fuelcell.p_kw_min,
                    'fc_requested_kw':sol.action['p_fc_kw'],'fc_commitment':sol.action['u_fc'],
                    'fc_executed_kw':ledger['p_fc_kw'],'unserved_kwh':ledger['p_unserved_kw']*prm.dt_h,
                    'el_clipping_kwh':max(0.,sol.action['p_el_kw']-ledger['p_el_kw'])*prm.dt_h,
                    'soc':next_state.battery.soc,'h2_kg':next_state.h2.m_kg,
                    'state_mismatch':mismatch,'balance_residual_kw':ledger['p_balance_error_kw'],
                    'fuel_l_diagnostic':ledger['diesel_fuel_l']}
            if abs(record['balance_residual_kw'])>1e-6:raise ArithmeticError('Power balance failed')
            if mismatch>1e-3:raise ArithmeticError('Large model/plant state mismatch')
            # Shadow may not call a post-hoc command clip a success.
            if shadow and sol.action['u_fc'] and (cap<prm.fuelcell.p_kw_min or ledger['p_fc_kw']<prm.fuelcell.p_kw_min):
                raise ArithmeticError('Shadow generated non-executable fuel cell command')
            trace.append(record)
            state=next_state
        except (RuntimeError,ArithmeticError,ValueError) as exc:
            failure={'step_index':t,'completed_steps':len(trace),'message':str(exc)}
            break
    complete=len(trace)==hours and failure is None
    soc_ok=complete and band['hard_terminal_soc_floor']-1e-9<=state.battery.soc<=band['hard_terminal_soc_ceiling']+1e-9
    h2_ok=complete and band['hard_terminal_h2_floor_kg']-1e-9<=state.h2.m_kg<=band['hard_terminal_h2_ceiling_kg']+1e-9
    return dict(status='COMPLETE' if soc_ok and h2_ok else 'COMPLETE_TARGET_MISSED' if complete else 'STOPPED_UNCERTIFIED',
        completed_steps=len(trace),hours=hours,failure=failure,terminal_soc=state.battery.soc,
        terminal_h2_kg=state.h2.m_kg,joint_reserve_met=bool(soc_ok and h2_ok),
        engineering_unserved_kwh=sum(x['unserved_kwh'] for x in trace),
        el_clipping_kwh=sum(x['el_clipping_kwh'] for x in trace),
        generic_fuel_l_diagnostic=sum(x['fuel_l_diagnostic'] for x in trace),
        guard_eligible_steps=guard_hours,guard_rows_added=counters['rows_added']),trace


def audit(*,profile='evening_peak',offsets=DEFAULT_OFFSETS,targets=DEFAULT_TARGETS,
          hours=24,horizon=12,soc=.5,margin_kw=SELECTED_MARGIN_KW,time_limit=12.,
          out=Path('results/gate3_closure_phase_o')):
    offsets=tuple(int(x) for x in offsets);targets=tuple(float(x) for x in targets)
    if margin_kw!=SELECTED_MARGIN_KW or hours<1 or horizon<1 or time_limit<=0 or not offsets or not targets or len(set(offsets))!=len(offsets) or len(set(targets))!=len(targets) or min(offsets)<24:
        raise ValueError('Invalid frozen shadow test matrix')
    prm,_=build_case('P4');_,loads,pvs=load_case(profile=profile)
    if max(offsets)+hours>len(loads):raise ValueError('Offset out of bounds')
    bands={t:validate_targets(soc,t,prm,.005,.25) for t in targets}
    rows=[];traces=[]
    for stress,(load_scale,pv_scale) in STRESSES.items():
        sl,sp=stress_trajectories(loads,pvs,load_scale,pv_scale)
        for target in targets:
            for offset in offsets:
                for policy in ('unchanged','shadow_fc_guard'):
                    result,trace=run_case(prm,sl,sp,offset,hours,horizon,bands[target],time_limit,policy=='shadow_fc_guard')
                    item=dict(stress=stress,target_h2_kg=target,offset=offset,policy=policy,**result)
                    item['strict_pass']=bool(assessed_success(item))
                    rows.append(item)
                    traces.extend(dict(stress=stress,target_h2_kg=target,offset=offset,policy=policy,**r) for r in trace)
    cases=pd.DataFrame(rows);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cases.to_csv(out/'shadow_cases.csv',index=False)
    pd.DataFrame(traces).to_csv(out/'shadow_dispatch_trace.csv',index=False)
    pairs=[]
    for (stress,target,offset),grp in cases.groupby(['stress','target_h2_kg','offset'],sort=False):
        b=grp[grp.policy=='unchanged'].iloc[0];s=grp[grp.policy=='shadow_fc_guard'].iloc[0]
        comparable=bool(b.strict_pass and s.strict_pass)
        pairs.append(dict(stress=stress,target_h2_kg=target,offset=offset,
            unchanged_strict_pass=bool(b.strict_pass),shadow_strict_pass=bool(s.strict_pass),
            both_strict_pass=comparable,
            fuel_difference_l_diagnostic_only=float(b.generic_fuel_l_diagnostic-s.generic_fuel_l_diagnostic) if comparable else None))
    pd.DataFrame(pairs).to_csv(out/'shadow_paired_admissibility.csv',index=False)
    b=cases[cases.policy=='unchanged'];s=cases[cases.policy=='shadow_fc_guard']
    hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ('src/controllers/milp_deterministic.py','src/sim/microgrid_simulator.py','src/experiments/gate3_closure_phase_o.py')}
    report=dict(status='GATE3_PHASE_O_SHADOW_FC_COMMITMENT_EXPERIMENT',margin_kw=margin_kw,
        cases_per_policy=len(b),baseline_strict_pass=int(b.strict_pass.sum()),shadow_strict_pass=int(s.strict_pass.sum()),
        shadow_all_strict_pass=bool(s.strict_pass.all()),
        known_failure_cases=[x for x in rows if x['stress']=='load_plus_5pct' and x['offset']==5200],
        conditional_guard_rows_total=int(s.guard_rows_added.sum()),source_sha256=hashes,
        controller_modified=False,plant_modified=False,solver_tolerances_modified=False,
        hard_terminals_relaxed=False,production_qualified=False,gate3_closed=False,
        correction_selected_for_production=False,
        caveat='Shadow row only prohibits first-hour FC commitment when hydrogen cannot support physical minimum. Passing synthetic scenarios is not deployment certification. Baseline/shadow fuel not comparable unless both complete, reserve compliant and strictly reliable.')
    (out/'gate3_closure_phase_o_verification.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','known_failure_cases')},indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',default='evening_peak');p.add_argument('--offsets',nargs='+',type=int,default=list(DEFAULT_OFFSETS))
    p.add_argument('--targets',nargs='+',type=float,default=list(DEFAULT_TARGETS))
    p.add_argument('--hours',type=int,default=24);p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--soc',type=float,default=.5);p.add_argument('--margin-kw',type=float,default=SELECTED_MARGIN_KW)
    p.add_argument('--time-limit',type=float,default=12.);p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_o'))
    audit(**vars(p.parse_args()))

if __name__=='__main__':main()
