"""Gate 4F: forecast-aware physical transition validation; unchanged controllers/plant.

All outcomes (including failed/partial runs) are retained. Only mutually strictly
admissible triplets can support a descriptive paired fuel comparison.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
from src.controllers.gate3_executable_dispatch import optimize_executable
from src.controllers.gate4_adaptive_reserve import CausalReserveHistory, optimize_adaptive_executable
from src.experiments.gate4h_executable_electrolyser import make_optimizer
from src.experiments.gate3_closure_phase_i import planning_inputs
from src.experiments.gate3_closure_phase_j import assessed_success
from src.experiments.gate3_closure_phase_k import stress_trajectories
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets
from src.sim.microgrid_simulator import step

OFFSETS=(1200,3200,5200,7200)
STRESSES={'nominal':(1.,1.),'load_plus_5pct':(1.05,1.),'pv_minus_5pct':(1.,.95)}
POLICIES=('deterministic','fixed_2kg','adaptive_release')
HOURS=24
HORIZON=12
MARGIN_KW=.0001


def terminal_constraints(prm, policy, reserve_kg, remaining):
    """Final-window SOC requirement and policy-specific H2 bounds.

    During earlier MPC horizons only the policy's hydrogen floor applies.
    """
    if policy=='adaptive_release':
        constraints={'hard_terminal_h2_floor_kg':float(reserve_kg)}
        if remaining<=HORIZON:
            soc=validate_targets(.5,0.,prm,.005,.25)
            constraints.update(hard_terminal_soc_floor=soc['hard_terminal_soc_floor'],
                               hard_terminal_soc_ceiling=soc['hard_terminal_soc_ceiling'])
        return constraints
    band=validate_targets(.5,2. if policy=='fixed_2kg' else 0.,prm,.005,.25)
    return band if remaining<=HORIZON else {'hard_terminal_h2_floor_kg':band['hard_terminal_h2_floor_kg']}


def run_case(prm,loads,pvs,offset,policy,time_limit,*,forecast_loads,forecast_pvs):
    _,state=build_case('P4')
    history=CausalReserveHistory()
    records=[];failure=None;release_events=0;cleaned=0;guard=0
    final_floor=0.;final_ceiling=prm.hydrogen.tank_kg
    for t in range(offset,offset+HOURS):
        remaining=offset+HOURS-t
        n=min(remaining,HORIZON)
        fl,fp=planning_inputs(forecast_loads,forecast_pvs,t,n,MARGIN_KW)
        # Predictions for hour t exist before actual hour t is revealed to history.
        predicted_net=float(fl[0]-fp[0]-MARGIN_KW)
        try:
            if policy=='adaptive_release':
                soc_constraint=terminal_constraints(prm,policy,history.reserve_kg,remaining)
                soc_constraint.pop('hard_terminal_h2_floor_kg')
                sol,certificate,decision=optimize_adaptive_executable(
                    state,fl,fp,prm,history=history,time_limit_s=time_limit,
                    _optimizer=make_optimizer(state,fl,fp,prm),
                    safety_h2_floor_kg=0.,**soc_constraint)
                reserve=float(decision.enforced_h2_floor_kg)
                release_events+=int(decision.emergency_released)
                score=float(decision.forecast_error_ratio)
                checked=int(decision.emergency_checked)
                released=int(decision.emergency_released)
            else:
                reserve=(1.75 if policy=='fixed_2kg' else 0.)
                sol,certificate=optimize_executable(state,fl,fp,prm,
                    _optimizer=make_optimizer(state,fl,fp,prm),time_limit_s=time_limit,**terminal_constraints(prm,policy,reserve,remaining))
                score=0.;checked=0;released=0
            final_floor=reserve
            final_ceiling=2.25 if policy=='fixed_2kg' else (.25 if policy=='deterministic' else prm.hydrogen.tank_kg)
            next_state,ledger=step(state,float(loads[t]),float(pvs[t]),sol.action,prm)
            # Re-execute the same action under the forecast first-hour inputs, from
            # the same immutable prior state. This separates numerical/model
            # inconsistency from the physically expected forecast-error response.
            forecast_state,forecast_ledger=step(state,float(fl[0]),float(fp[0]),sol.action,prm)
            model_mismatch=max(abs(forecast_state.battery.soc-sol.planned[0]['planned_soc']),
                               abs(forecast_state.h2.m_kg-sol.planned[0]['planned_h2_kg']))
            mismatch=max(abs(next_state.battery.soc-sol.planned[0]['planned_soc']),
                         abs(next_state.h2.m_kg-sol.planned[0]['planned_h2_kg']))
            forecast_induced_soc=float(next_state.battery.soc-forecast_state.battery.soc)
            forecast_induced_h2=float(next_state.h2.m_kg-forecast_state.h2.m_kg)
            clip=max(0.,float(sol.action['p_el_kw'])-float(ledger['p_el_kw']))*prm.dt_h
            balance=abs(float(ledger['p_balance_error_kw']))
            if balance>1e-6 or abs(float(forecast_ledger['p_balance_error_kw']))>1e-6 or model_mismatch>1e-3:
                raise ArithmeticError('Physical balance or forecast-reference model/plant mismatch')
            if sol.action['u_fc'] and float(ledger['p_fc_kw']) < prm.fuelcell.p_kw_min:
                raise ArithmeticError('Non-executable fuel cell command')
            records.append(dict(step_index=t,forecast_net_kw=predicted_net,
                observed_net_kw=float(loads[t]-pvs[t]),reserve_kg=reserve,
                error_ratio=score,emergency_checked=checked,emergency_released=released,
                cleaned_el_kw=float(certificate.cleaned_el_off_kw),
                fc_guard_applied=bool(certificate.fc_guard_applied),
                unserved_kwh=float(ledger['p_unserved_kw'])*prm.dt_h,
                el_clipping_kwh=clip,diesel_fuel_l=float(ledger['diesel_fuel_l']),
                p_balance_error_kw=balance,state_mismatch=mismatch,
                forecast_reference_mismatch=model_mismatch,
                forecast_induced_soc_delta=forecast_induced_soc,
                forecast_induced_h2_delta_kg=forecast_induced_h2,
                soc=float(next_state.battery.soc),h2_kg=float(next_state.h2.m_kg)))
            cleaned+=int(certificate.cleaned_el_off_kw>0)
            guard+=int(certificate.fc_guard_applied)
            # Causality: append only after actual physical step has executed.
            history.observe_completed_hour(predicted_net_load_kw=predicted_net,
                actual_load_kw=float(loads[t]),actual_pv_kw=float(pvs[t]))
            state=next_state
        except (RuntimeError,ArithmeticError,ValueError,TypeError) as exc:
            failure={'step_index':t,'message':str(exc)}
            break
    complete=len(records)==HOURS and failure is None
    soc_ok=complete and .495-1e-9<=state.battery.soc<=.505+1e-9
    h2_ok=complete and final_floor-1e-9<=state.h2.m_kg<=final_ceiling+1e-9
    result=dict(policy=policy,offset=offset,status='COMPLETE' if soc_ok and h2_ok else
        'COMPLETE_TARGET_MISSED' if complete else 'STOPPED_UNCERTIFIED',
        completed_steps=len(records),hours=HOURS,failure=str(failure) if failure else '',
        terminal_soc=float(state.battery.soc),terminal_h2_kg=float(state.h2.m_kg),
        joint_reserve_met=bool(soc_ok and h2_ok),
        engineering_unserved_kwh=sum(x['unserved_kwh'] for x in records),
        el_clipping_kwh=sum(x['el_clipping_kwh'] for x in records),
        generic_fuel_l_diagnostic=sum(x['diesel_fuel_l'] for x in records),
        emergency_release_count=release_events,cleaned_el_off_steps=cleaned,
        fc_guard_steps=guard,observed_history_steps=history.count,
        terminal_enforced_h2_floor_kg=final_floor)
    result['strict_pass']=bool(assessed_success(result))
    return result,records


def paired_admissibility(cases):
    groups={}
    for item in cases:
        key=(item['stress'],item['offset'])
        groups.setdefault(key,{})[item['policy']]=item
    if len(groups)!=12 or any(set(group)!=set(POLICIES) for group in groups.values()):
        raise ValueError('Incomplete 36-case comparison matrix')
    pairs=[]
    for (stress,offset),group in sorted(groups.items()):
        eligible=all(group[p]['strict_pass'] for p in POLICIES)
        pairs.append(dict(stress=stress,offset=offset,all_three_strict=eligible,
            deterministic_status=group['deterministic']['status'],
            fixed_status=group['fixed_2kg']['status'],
            adaptive_status=group['adaptive_release']['status'],
            adaptive_minus_fixed_diesel_l=(group['adaptive_release']['generic_fuel_l_diagnostic']-
                group['fixed_2kg']['generic_fuel_l_diagnostic']) if eligible else '',
            adaptive_minus_deterministic_diesel_l=(group['adaptive_release']['generic_fuel_l_diagnostic']-
                group['deterministic']['generic_fuel_l_diagnostic']) if eligible else ''))
    return pairs


def write_csv(path,items):
    if not items: raise ValueError('No output rows')
    with path.open('w',encoding='utf-8',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(items[0]))
        writer.writeheader();writer.writerows(items)


def audit(*,out=Path('results/gate4h_el_executability'),time_limit=12.,profile='evening_peak'):
    if not math.isfinite(time_limit) or time_limit<=0: raise ValueError('Invalid time limit')
    params,_=build_case('P4')
    _,load,pv=load_case(profile=profile)
    if max(OFFSETS)+HOURS>len(load):raise ValueError('Insufficient profile length')
    cases=[];traces=[]
    for stress,(ls,ps) in STRESSES.items():
        sl,sp=stress_trajectories(load,pv,ls,ps)
        for offset in OFFSETS:
            for policy in POLICIES:
                result,trace=run_case(params,sl,sp,offset,policy,time_limit,
                    forecast_loads=load,forecast_pvs=pv)
                cases.append(dict(stress=stress,**result))
                traces.extend(dict(stress=stress,offset=offset,policy=policy,**row) for row in trace)
    pairs=paired_admissibility(cases)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'gate4h_cases.csv',cases)
    write_csv(out/'gate4h_dispatch_trace.csv',traces)
    write_csv(out/'gate4h_paired_admissibility.csv',pairs)
    report=dict(status='GATE4H_EL_FIRST_HOUR_EXECUTABLE_REPLAY',case_count=len(cases),
        strict_pass_by_policy={p:sum(int(r['strict_pass']) for r in cases if r['policy']==p) for p in POLICIES},
        admissible_triplets=sum(int(p['all_three_strict']) for p in pairs),
        emergency_release_events=sum(r['emergency_release_count'] for r in cases if r['policy']=='adaptive_release'),
        stopped_cases=[{'stress':r['stress'],'offset':r['offset'],'policy':r['policy'],
            'failure':r['failure']} for r in cases if r['status']!='COMPLETE'],
        forecast_design='Ex-ante unstressed reference history forecast; scaled realised load/PV—no future observations fed to optimiser',
        adaptive_max_reserve_kg=max((r['reserve_kg'] for r in traces if r['policy']=='adaptive_release'),default=0.),
        forecast_mismatch_max_kw=max((abs(r['forecast_net_kw']-r['observed_net_kw']) for r in traces),default=0.),
        adaptive_history_warmed_steps=sum(int(r['policy']=='adaptive_release' and r['error_ratio']>0) for r in traces),
        forecast_reference_max_mismatch=max((r['forecast_reference_mismatch'] for r in traces),default=0.),
        forecast_induced_max_mismatch=max((max(abs(r['forecast_induced_soc_delta']),abs(r['forecast_induced_h2_delta_kg'])) for r in traces),default=0.),
        gate4_closed=False,production_qualified=False,fuel_savings_claim_authorised=False,
        unchanged_plant=True,unchanged_solver_tolerances=True,
        caveat='Forecast-reference model residual checked separately from realised forecast-induced state deviations. Same 36 synthetic cases. No production change, no fuel-saving claim.')
    (out/'gate4h_verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('results/gate4h_el_executability'))
    parser.add_argument('--time-limit',type=float,default=12.)
    args=parser.parse_args()
    audit(**vars(args))

if __name__=='__main__':main()
