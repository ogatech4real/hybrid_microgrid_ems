"""Gate 3C controlled comparison. Not a publication-grade performance claim.

Each controller starts from an independent identical plant state and sees identical
realised demand/PV. Only the MILP and legacy heuristic receive causal forecasts.
End-of-window inventory changes are reported rather than masked using an arbitrary
fuel equivalence. Strict terminal matching is a report acceptance criterion, not
an optimisation constraint; unmatched runs cannot establish fuel superiority.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from src.controllers import rule_based, mpc_deterministic
from src.controllers.milp_deterministic import optimize
from src.experiments.gate3b_predictive import build_case, causal_forecast, conservative_fallback
from src.experiments.gate2_community_foundation import load_monthly_sales, load_nsrdb_polar, reconstruct_hourly_sales
from src.experiments.gate2c_adequacy import pv_tilted_kw
from src.sim.microgrid_simulator import step
from src.experiments.gate3e_accounting import joint_inventory, diagnose_relaxation

CONTROLLERS=('rule_based','legacy_heuristic','milp_causal')

def load_case(*, profile='evening_peak',loss_fraction=.05):
    if profile not in ('flat','evening_peak','dual_peak'):
        raise ValueError('Unsupported demand profile')
    if not (0<=loss_fraction<1):raise ValueError('Invalid distribution loss fraction')
    root=Path(__file__).resolve().parents[2]
    mon=load_monthly_sales(root/'data/external/public_monthly_sales.csv','Shageluk',2019)
    weather=load_nsrdb_polar(root/'data/external/shageluk_nsrdb_polar_2019.csv',2019)
    demand=(reconstruct_hourly_sales(mon,2019,profile)/(1-loss_fraction)).to_numpy(dtype=float)
    pv=pv_tilted_kw(weather,400.,60.).to_numpy(dtype=float)
    assert len(demand)==len(pv)==8760
    return weather.index,demand,pv

def terminal_metrics(initial,final,prm,*,soc_tol=.01,h2_tol_kg=1.):
    """Terminal state difference in actual stored units; no fictitious fuel savings."""
    delta_b=(final.battery.soc-initial.battery.soc)*prm.battery.e_kwh
    delta_h=final.h2.m_kg-initial.h2.m_kg
    matched=abs(delta_b)<=soc_tol*prm.battery.e_kwh+1e-9 and abs(delta_h)<=h2_tol_kg+1e-9
    return {'battery_delta_kwh':float(delta_b),'hydrogen_delta_kg':float(delta_h),
            'terminal_match':bool(matched),
            'battery_shortfall_kwh':float(max(0,-delta_b)),
            'hydrogen_shortfall_kg':float(max(0,-delta_h))}

def reliability_metrics(power_shortfalls_kw, dt_h, *, event_threshold_kw=0.001, energy_threshold_kwh=0.001):
    """Separate floating-point shortfalls from reportable interruptions.

    A loss event requires power strictly above the independently declared
    engineering threshold; raw shortfall is retained for auditing.  The energy
    threshold is applied per interval, not retrospectively to the annual sum.
    """
    if event_threshold_kw < 0 or energy_threshold_kwh < 0 or dt_h <= 0:
        raise ValueError('Invalid shortfall thresholds or time step')
    p = np.asarray(power_shortfalls_kw, dtype=float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or (p < -1e-9).any():
        raise ValueError('Invalid shortfall series')
    p = np.maximum(p, 0.)
    event = (p > event_threshold_kw) & (p * dt_h > energy_threshold_kwh)
    return {'raw_unserved_kwh':float(np.sum(p)*dt_h),
            'engineering_unserved_kwh':float(np.sum(p[event])*dt_h),
            'engineering_lolp_fraction':float(np.mean(event)),
            'engineering_loss_event_count':int(np.sum(event)),
            'shortfall_event_threshold_kw':float(event_threshold_kw),
            'shortfall_energy_threshold_kwh_per_step':float(energy_threshold_kwh)}


def pairwise_terminal_admissibility(summaries, *, reliability_tol_kwh=.001):
    """Only compare same-plant runs with matched end states and reliability.

    No invented recharge fuel, no energy-to-diesel conversion factor.
    """
    ans=[]
    for i,left in enumerate(summaries):
        for right in summaries[i+1:]:
            same_plant=left['plant']==right['plant'] and left['profile']==right['profile'] and left['loss_fraction']==right['loss_fraction']
            inventory_ok=left['terminal_match'] and right['terminal_match']
            reliability_ok=abs(left['engineering_unserved_kwh']-right['engineering_unserved_kwh'])<=reliability_tol_kwh
            fallbacks_ok=left['fallback_count']==right['fallback_count']==0
            no_guard_relaxations=left.get('hard_terminal_relaxations',0)==right.get('hard_terminal_relaxations',0)==0
            ans.append({'controller_a':left['controller'],'controller_b':right['controller'],
                 'same_plant_and_inputs':bool(same_plant),'both_ends_match_initial':bool(inventory_ok),
                 'similar_engineering_reliability':bool(reliability_ok),
                 'no_fallbacks':bool(fallbacks_ok),'no_hard_terminal_relaxations':bool(no_guard_relaxations),
                 'strict_fuel_comparison_admissible':bool(same_plant and inventory_ok and reliability_ok and fallbacks_ok and no_guard_relaxations),
                 'fuel_difference_l_DIAGNOSTIC_ONLY':float(left['fuel_l_generic_NOT_VALIDATED']-right['fuel_l_generic_NOT_VALIDATED'])})
    return ans


def compare(*,plant='P4',profile='evening_peak',loss_fraction=.05,offset=3500,steps=24,horizon=12,
            time_limit=12.,controllers=CONTROLLERS,out=Path('results/gate3c_comparison'),
            soc_tolerance=.01,h2_tolerance_kg=1.,
            event_threshold_kw=.001,energy_threshold_kwh=.001,
            terminal_policy="diagnostic", hard_target_slack_soc=0.005,
            initial_states=None, return_final_states=False):
    if not 0<=offset or not 1<=steps or not 1<=horizon or time_limit<=0:raise ValueError('Invalid replay arguments')
    if event_threshold_kw<0 or energy_threshold_kwh<0:raise ValueError('Invalid reliability thresholds')
    if terminal_policy not in ('diagnostic','end_guard','joint_band') or not 0<=hard_target_slack_soc<=soc_tolerance:
        raise ValueError('Invalid Gate 3D terminal policy or SOC slack')
    if not 0<=soc_tolerance<=1 or h2_tolerance_kg<0:raise ValueError('Invalid inventory tolerances')
    unknown=set(controllers)-set(CONTROLLERS)
    if unknown or not controllers or len(set(controllers))!=len(controllers):raise ValueError('Invalid controller selection')
    idx,load,pv=load_case(profile=profile,loss_fraction=loss_fraction)
    if offset<24 or offset+steps>len(load):raise ValueError('Window requires 24-hour causal history and full records')
    rows=[];summaries=[];final_states={}
    for controller in controllers:
        prm,state=build_case(plant)
        if initial_states is not None:
            from src.sim.microgrid_simulator import validate
            if set(initial_states)!=set(controllers):raise ValueError('Initial states must match controllers')
            state=initial_states[controller]
            validate(prm,state)
        initial=state
        fallback_count=0; solver_times=[]; gaps=[]; forecast_errors=[]
        hard_attempts=0; hard_successes=0; hard_relaxations=0; hard_messages=[]; oracle_tests=0; oracle_feasible=0; oracle_failed=0
        cfg=mpc_deterministic.MPCConfig(horizon_steps=horizon,w_diesel=1.,w_curt=.02,w_unserved=1e6)
        for t in range(offset,offset+steps):
            # Guard runs truncate the planning horizon at the evaluation endpoint;
            # a reserve floor on a later date is NOT an end-of-evaluation guarantee.
            n=min(horizon,len(load)-t,offset+steps-t) if terminal_policy in ('end_guard','joint_band') else min(horizon,len(load)-t)
            fload=causal_forecast(load,t,n)
            fpv=causal_forecast(pv,t,n)
            if n>1:forecast_errors.append(abs(fpv[1]-pv[t+1]))
            tic=time.perf_counter();fallback=False;reason='';solver_status='not_applicable';gap=np.nan
            hard_attempted=False;hard_relaxed=False;hard_reason='';hard_diagnosis='not_attempted'
            if controller=='rule_based':
                action=rule_based.decide(state,float(load[t]),float(pv[t]),prm,rule_based.RuleBasedConfig(h2_reserve_kg=min(10.,prm.hydrogen.tank_kg)))
            elif controller=='legacy_heuristic':
                action=mpc_deterministic.solve_first_action(state,fpv,fload,prm,cfg)
            else:
                try:
                    # Evaluation-end constraint only enters forecasts when the
                    # actual endpoint is within the MPC horizon. No future actual
                    # measurements are supplied. Hard infeasibility is auditable.
                    hard_attempted=(terminal_policy in ('end_guard','joint_band') and t+n>=offset+steps)
                    if hard_attempted:hard_attempts+=1
                    try:
                        sol=optimize(state,fload,fpv,prm,time_limit_s=time_limit,
                            terminal_soc_target=.5,terminal_h2_target_kg=0. if plant=='P4' else None,
                            hard_terminal_soc_floor=(initial.battery.soc-hard_target_slack_soc) if hard_attempted else None,
                            hard_terminal_h2_floor_kg=max(0.,initial.h2.m_kg-h2_tolerance_kg) if hard_attempted and plant=='P4' else None,
                            hard_terminal_soc_ceiling=min(prm.battery.soc_max,initial.battery.soc+soc_tolerance) if hard_attempted and terminal_policy=='joint_band' else None,
                            hard_terminal_h2_ceiling_kg=min(prm.hydrogen.tank_kg,initial.h2.m_kg+h2_tolerance_kg) if hard_attempted and terminal_policy=='joint_band' and plant=='P4' else None)
                        if hard_attempted:hard_successes+=1;hard_diagnosis='hard_target_solved'
                    except RuntimeError as hard_exc:
                        if not hard_attempted:raise
                        hard_relaxed=True;hard_relaxations+=1;hard_reason=str(hard_exc);hard_messages.append(hard_reason)
                        # Diagnostic oracle uses future realised observations ONLY for retrospective analysis,
                        # NEVER for actual dispatch. Failure is not a certificate of physical infeasibility.
                        oracle_result=None
                        if terminal_policy=='joint_band':
                            oracle_tests+=1
                            try:
                                optimize(state,load[t:t+n],pv[t:t+n],prm,time_limit_s=time_limit,
                                    hard_terminal_soc_floor=initial.battery.soc-hard_target_slack_soc,
                                    hard_terminal_soc_ceiling=min(prm.battery.soc_max,initial.battery.soc+soc_tolerance),
                                    hard_terminal_h2_floor_kg=max(0.,initial.h2.m_kg-h2_tolerance_kg) if plant=='P4' else None,
                                    hard_terminal_h2_ceiling_kg=min(prm.hydrogen.tank_kg,initial.h2.m_kg+h2_tolerance_kg) if plant=='P4' else None)
                                oracle_result=True;oracle_feasible+=1
                            except (RuntimeError,ValueError):
                                oracle_result=False;oracle_failed+=1
                        hard_diagnosis=diagnose_relaxation(True,oracle_result)
                        sol=optimize(state,fload,fpv,prm,time_limit_s=time_limit,
                            terminal_soc_target=.5,terminal_h2_target_kg=0. if plant=='P4' else None)
                    action=sol.action;solver_status=sol.status;gap=sol.secondary_mip_gap if sol.secondary_mip_gap is not None else np.nan
                    if sol.status!='optimal':raise RuntimeError('Non-optimal solver status')
                    nxt,ledger=step(state,float(load[t]),float(pv[t]),action,prm)
                    planned=sol.planned[0]
                    discrepancy=max(abs(ledger['p_unserved_kw']-planned['predicted_unserved_kw']),
                                    abs(ledger['soc']-planned['planned_soc']),
                                    abs(ledger['h2_kg']-planned['planned_h2_kg']),
                                    abs(ledger['p_dg_kw']-action['p_dg_kw']),
                                    abs(ledger['p_fc_kw']-action['p_fc_kw']),
                                    abs(ledger['p_el_kw']-action['p_el_kw']))
                    if discrepancy>1e-3 or abs(ledger['p_balance_error_kw'])>1e-6:
                        raise ArithmeticError('Optimiser-plant first-step mismatch')
                except (ValueError,RuntimeError,ArithmeticError) as exc:
                    fallback=True;fallback_count+=1;reason=str(exc);solver_status='fallback'
                    action=conservative_fallback(state,float(load[t]),float(pv[t]),prm)
            if controller!='milp_causal' or fallback:
                nxt,ledger=step(state,float(load[t]),float(pv[t]),action,prm)
            elapsed=time.perf_counter()-tic
            if controller=='milp_causal':solver_times.append(elapsed);gaps.append(gap)
            rows.append({'controller':controller,'plant':plant,'profile':profile,'loss_fraction':loss_fraction,
                'timestamp_utc':str(idx[t]),'step_index':t,'forecast_mode':'causal' if controller!='rule_based' else 'none',
                'solver_status':solver_status,'solver_seconds':elapsed if controller=='milp_causal' else np.nan,
                'mip_gap':gap,'fallback':fallback,'fallback_reason':reason,
                'hard_terminal_attempted':hard_attempted,'hard_terminal_relaxed':hard_relaxed,
                'hard_terminal_relax_reason':hard_reason,'hard_terminal_diagnosis':hard_diagnosis,**ledger})
            state=nxt
        final_states[controller]=state
        a=[r for r in rows if r['controller']==controller]
        terminal=terminal_metrics(initial,state,prm,soc_tol=soc_tolerance,h2_tol_kg=h2_tolerance_kg)
        joint=joint_inventory(initial,state,prm,soc_tolerance=soc_tolerance,h2_tolerance_kg=h2_tolerance_kg)
        reliability=reliability_metrics([r['p_unserved_kw'] for r in a],prm.dt_h,event_threshold_kw=event_threshold_kw,energy_threshold_kwh=energy_threshold_kwh)
        summaries.append({'controller':controller,'plant':plant,'profile':profile,'loss_fraction':loss_fraction,
            'start_utc':str(idx[offset]),'end_utc':str(idx[offset+steps-1]),'steps':steps,
            'fuel_l_generic_NOT_VALIDATED':float(sum(r['diesel_fuel_l'] for r in a)),
            'diesel_runtime_h':float(sum(r['u_dg']*prm.dt_h for r in a)),
            'unserved_kwh':float(sum(r['p_unserved_kw']*prm.dt_h for r in a)),
            'lolp_fraction':reliability['engineering_lolp_fraction'],
            **reliability,
            'pv_curtailment_kwh':float(sum(r['p_pv_curt_kw']*prm.dt_h for r in a)),
            'nonpv_dump_kwh':float(sum(r['p_dump_kw']*prm.dt_h for r in a)),
            'battery_throughput_kwh':float(sum(r['bat_throughput_kwh'] for r in a)),
            'starting_battery_soc':float(initial.battery.soc),'final_battery_soc':float(state.battery.soc),
            'starting_hydrogen_kg':float(initial.h2.m_kg),'final_hydrogen_kg':float(state.h2.m_kg),
            **terminal,**{('joint_'+k):v for k,v in joint.items()},'fallback_count':fallback_count,
            'terminal_policy':terminal_policy,'hard_terminal_attempts':hard_attempts,
            'hard_terminal_successes':hard_successes,'hard_terminal_relaxations':hard_relaxations,
            'terminal_optimisation_relaxed':hard_relaxations>0,
            'oracle_diagnostic_tests':oracle_tests,'oracle_hard_target_feasible':oracle_feasible,
            'oracle_hard_target_failed':oracle_failed,
            'max_balance_residual_kw':max(abs(r['p_balance_error_kw']) for r in a),
            'max_solver_seconds':max(solver_times) if solver_times else None,
            'mean_lead1_pv_error_kw':float(np.mean(forecast_errors)) if forecast_errors and controller!='rule_based' else None})
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'dispatch_all.csv',index=False)
    pd.DataFrame(summaries).to_csv(out/'controller_summary.csv',index=False)
    pd.DataFrame(pairwise_terminal_admissibility(summaries)).to_csv(out/'pairwise_admissibility.csv',index=False)
    all_match=all(s['terminal_match'] for s in summaries)
    reliability_equal=max(s['unserved_kwh'] for s in summaries)-min(s['unserved_kwh'] for s in summaries)<=1e-3
    report={'case':'Shageluk 2019 synthetic hourly reconstruction','plant':plant,'profile':profile,
        'loss_fraction':loss_fraction,'offset':offset,'steps':steps,'horizon':horizon,
        'controllers':list(controllers),'terminal_soc_tolerance_fraction':soc_tolerance,
        'terminal_h2_tolerance_kg':h2_tolerance_kg,
        'all_terminal_states_matched_to_initial':all_match,
        'similar_reliability_tolerance_kwh':reliability_equal,
        'engineering_shortfall_threshold_kw':event_threshold_kw,
        'engineering_shortfall_energy_threshold_kwh':energy_threshold_kwh,
        'strict_fuel_comparison_admissible':bool(all_match and reliability_equal and all(s['fallback_count']==0 and s['hard_terminal_relaxations']==0 for s in summaries)),
        'caveat':'Even admissible comparisons use UNVALIDATED diesel coefficients and reconstructed load; not measured savings.',
        'terminal_method':'hard end-of-window SOC floor attempted using causal forecasts; infeasibility reverts to auditable soft target' if terminal_policy=='end_guard' else 'end-state screening only; unmatched results NOT fuel comparable; no terminal correction invented',
        'terminal_policy':terminal_policy,'hard_target_slack_soc':hard_target_slack_soc,
        'gate3e_joint_band_is_evaluation_endpoint_only':terminal_policy=='joint_band',
        'oracle_warning':'Retrospective only; cannot be used for control or prove physical infeasibility',
        'solver_claim':'HiGHS MILP vs legacy heuristic; no validated stochastic/chance constrained MPC',
        'pairwise_terminal_admissibility':pairwise_terminal_admissibility(summaries),
        'results':summaries}
    (out/'comparison_verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    if return_final_states: report['_final_states']=final_states
    return report

def main():
    ap=argparse.ArgumentParser(description='Controlled diagnostic controller comparisons')
    ap.add_argument('--plant',choices=['P2','P3','P4'],default='P4')
    ap.add_argument('--profile',choices=['flat','evening_peak','dual_peak'],default='evening_peak')
    ap.add_argument('--loss-fraction',type=float,default=.05)
    ap.add_argument('--offset',type=int,default=3500)
    ap.add_argument('--steps',type=int,default=24)
    ap.add_argument('--horizon',type=int,default=12)
    ap.add_argument('--time-limit',type=float,default=12.)
    ap.add_argument('--event-threshold-kw',type=float,default=.001)
    ap.add_argument('--event-energy-threshold-kwh',type=float,default=.001)
    ap.add_argument('--out',type=Path,default=Path('results/gate3c_comparison'))
    ap.add_argument('--controllers',nargs='+',choices=CONTROLLERS,default=list(CONTROLLERS))
    ap.add_argument('--terminal-policy',choices=['diagnostic','end_guard','joint_band'],default='diagnostic')
    a=ap.parse_args();report=compare(plant=a.plant,profile=a.profile,loss_fraction=a.loss_fraction,
        offset=a.offset,steps=a.steps,horizon=a.horizon,time_limit=a.time_limit,out=a.out,controllers=tuple(a.controllers),terminal_policy=a.terminal_policy,event_threshold_kw=a.event_threshold_kw,energy_threshold_kwh=a.event_energy_threshold_kwh)
    print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))
    print(pd.DataFrame(report['results'])[['controller','fuel_l_generic_NOT_VALIDATED','unserved_kwh','battery_delta_kwh','hydrogen_delta_kg','terminal_match','fallback_count']].to_string(index=False))

if __name__=='__main__':main()
