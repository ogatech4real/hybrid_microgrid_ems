"""Gate 3G-D: isolated, causal, *experimental* end-of-window reserve-aware MILP.

The baseline controllers are not modified. Every step uses measured present and
past-only forecasts. The hard target is at the evaluation endpoint and the
planning horizon is truncated there. For evaluation periods longer than the
forecast horizon, interim solves use physical bounds only; endpoint bands are
enforced only when the evaluation endpoint enters the horizon. This does not
guarantee prospective feasibility. An uncertified/infeasible solve stops that
experimental trajectory without substituting an unguarded dispatch action.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import pandas as pd
from src.controllers.milp_deterministic import optimize
from src.experiments.gate3b_predictive import build_case, causal_forecast
from src.experiments.gate3c_comparison import compare, load_case, reliability_metrics
from src.experiments.gate3gb_feasibility import validate_targets, classify
from src.sim.microgrid_simulator import step


def solve_guarded(state, prm, future_load, future_pv, band, time_limit, *, enforce_terminal=True):
    """No unguarded retry, no injected realised future observation."""
    if len(future_load) != len(future_pv) or not len(future_load):
        raise ValueError('Invalid forecast horizon')
    if not isinstance(enforce_terminal, bool):
        raise ValueError("enforce_terminal must be boolean")
    bounds = band if enforce_terminal else {}
    return optimize(state, future_load, future_pv, prm, time_limit_s=time_limit,
                    terminal_soc_target=None, terminal_h2_target_kg=None, **bounds)


def replay_variant(*, plant='P4', profile='evening_peak', offset=2496,
                   hours=12, horizon=12, soc=.5, h2=0., soc_slack=.005,
                   h2_slack=.25, time_limit=12.):
    if plant != 'P4' or hours < 1 or horizon < 1 or offset < 24 or time_limit <= 0:
        raise ValueError('Invalid experiment settings')
    idx, loads, pvs = load_case(profile=profile)
    if offset + hours > len(loads):raise ValueError('Window exceeds data')
    prm, state = build_case(plant)
    band=validate_targets(soc,h2,prm,soc_slack,h2_slack)
    history=[]; failure=None
    terminal_enforcement_steps=0; interim_steps=0
    for t in range(offset,offset+hours):
        remaining=offset+hours-t
        n=min(horizon,remaining)
        enforce_terminal=remaining<=horizon
        fload=causal_forecast(loads,t,n)
        fpv=causal_forecast(pvs,t,n)
        try:
            if enforce_terminal:
                sol=solve_guarded(state,prm,fload,fpv,band,time_limit)
            else:
                sol=solve_guarded(state,prm,fload,fpv,band,time_limit,enforce_terminal=False)
            if sol.status!='optimal' or bool(sol.hard_terminal_enforced)!=enforce_terminal:
                raise RuntimeError('Uncertified solution or incorrect terminal enforcement state')
            nxt,ledger=step(state,float(loads[t]),float(pvs[t]),sol.action,prm)
            predicted=sol.planned[0]
            discrepancy=max(abs(ledger['p_unserved_kw']-predicted['predicted_unserved_kw']),
                            abs(ledger['soc']-predicted['planned_soc']),
                            abs(ledger['h2_kg']-predicted['planned_h2_kg']),
                            abs(ledger['p_dg_kw']-sol.action['p_dg_kw']),
                            abs(ledger['p_fc_kw']-sol.action['p_fc_kw']),
                            abs(ledger['p_el_kw']-sol.action['p_el_kw']))
            if discrepancy>1e-3 or abs(ledger['p_balance_error_kw'])>1e-6:
                raise ArithmeticError('First-step optimiser/plant discrepancy')
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            failure={'step_index':t,'completed_steps':len(history),
                     'classification':classify(str(exc)) if not isinstance(exc,ArithmeticError) else 'MODEL_PLANT_MISMATCH',
                     'message':str(exc)}
            break
        terminal_enforcement_steps+=int(enforce_terminal)
        interim_steps+=int(not enforce_terminal)
        history.append({'step_index':t,'timestamp_utc':str(idx[t]),
                        'evaluation_endpoint_step':offset+hours,
                        'planning_endpoint_step':t+n,
                        'terminal_band_applicable':enforce_terminal,
                        'solver_status':sol.status,'hard_terminal_enforced':sol.hard_terminal_enforced,
                        'target_soc':soc,'target_h2_kg':h2,**ledger})
        state=nxt
    complete=failure is None and len(history)==hours
    battery_ok=bool(complete and band['hard_terminal_soc_floor']-1e-7<=state.battery.soc<=band['hard_terminal_soc_ceiling']+1e-7)
    h2_ok=bool(complete and band['hard_terminal_h2_floor_kg']-1e-7<=state.h2.m_kg<=band['hard_terminal_h2_ceiling_kg']+1e-7)
    reliability=reliability_metrics([r['p_unserved_kw'] for r in history],prm.dt_h) if history else None
    report={'controller':'milp_reserve_experimental','status':'COMPLETE' if complete else 'STOPPED_UNCERTIFIED',
            'information_policy':'current-hour measured; forecasts for future steps derived only from indices before decision',
            'completed_steps':len(history),'requested_steps':hours,'failure':failure,
            'reserve_semantics':'evaluation_endpoint_only_when_visible',
            'interim_unconstrained_reserve_steps':interim_steps,
            'hard_terminal_enforcement_steps':terminal_enforcement_steps,
            'terminal_feasibility_guaranteed_before_visibility':False,
            'target_soc':soc,'target_h2_kg':h2,'soc_slack':soc_slack,'h2_slack_kg':h2_slack,
            'terminal_battery_soc':float(state.battery.soc),'terminal_h2_kg':float(state.h2.m_kg),
            'battery_target_met':battery_ok,'hydrogen_target_met':h2_ok,
            'joint_target_met':bool(battery_ok and h2_ok),
            'generic_fuel_l_DIAGNOSTIC_ONLY':sum(r['diesel_fuel_l'] for r in history),
            'engineering_unserved_kwh':reliability['engineering_unserved_kwh'] if reliability else None,
            'max_balance_residual_kw':max((abs(r['p_balance_error_kw']) for r in history),default=None),
            'fallback_count':0,'hard_terminal_relaxations':0,
            'validated_fuel_savings_claim_admissible':False}
    return report,history


def run(*,plant='P4',profile='evening_peak',offset=2496,hours=12,horizon=12,
        soc_targets=(.5,),h2_targets=(0.,2.),soc_slack=.005,h2_slack=.25,
        time_limit=12.,out=Path('results/gate3gd_reserve')):
    prm,_=build_case(plant)
    bands=[(s,h,validate_targets(s,h,prm,soc_slack,h2_slack)) for s in soc_targets for h in h2_targets]
    if not bands:raise ValueError('Empty target grid')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # Baselines replay ONCE without experimental target enforcement.
    base=compare(plant=plant,profile=profile,offset=offset,steps=hours,horizon=horizon,
                 time_limit=time_limit,terminal_policy='diagnostic',out=out/'unchanged_baselines')
    reports=[]
    for s,h,_ in bands:
        report,history=replay_variant(plant=plant,profile=profile,offset=offset,hours=hours,
            horizon=horizon,soc=s,h2=h,soc_slack=soc_slack,h2_slack=h2_slack,time_limit=time_limit)
        key=f'soc_{s:.3f}_h2_{h:.3f}'.replace('.','p')
        pd.DataFrame(history).to_csv(out/f'{key}_dispatch.csv',index=False)
        reports.append(report)
    pd.DataFrame(reports).to_csv(out/'experimental_target_screen.csv',index=False)
    result={'status':'GATE3GD_EXPERIMENTAL_CAUSAL_RESERVE_DIAGNOSTIC',
            'baseline_controllers_unchanged':True,'baseline_results':base['results'],
            'plant':plant,'profile':profile,'offset':offset,'hours':hours,'horizon':horizon,
            'experimental_runs':reports,'validated_fuel_savings_claim_admissible':False,
            'limitation':'Synthetic plant and generic diesel coefficients; no physical validation. Before the terminal endpoint enters the planning horizon there is no guarantee of subsequent joint reserve feasibility. Stopped runs cannot be compared as completed trajectories.'}
    (out/'gate3gd_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plant',choices=['P4'],default='P4')
    p.add_argument('--profile',choices=['flat','evening_peak','dual_peak'],default='evening_peak')
    p.add_argument('--offset',type=int,default=2496)
    p.add_argument('--hours',type=int,default=12)
    p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--soc-targets',type=float,nargs='+',default=[.5])
    p.add_argument('--h2-targets',type=float,nargs='+',default=[0.,2.])
    p.add_argument('--soc-slack',type=float,default=.005)
    p.add_argument('--h2-slack',type=float,default=.25)
    p.add_argument('--time-limit',type=float,default=12.)
    p.add_argument('--out',type=Path,default=Path('results/gate3gd_reserve'))
    r=run(**vars(p.parse_args()))
    print(json.dumps({k:v for k,v in r.items() if k!='baseline_results'},indent=2))

if __name__=='__main__':main()
