"""Phase L: read-only replay with pre-failure model/plant transition snapshots.

No controller, model, simulator, tolerance, or reserve modification. The stopping
criterion is exactly the Phase I guard (max(|SOC difference|, |H2 difference|)>1e-3).
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
from src.controllers.milp_deterministic import optimize
from src.experiments.gate3_closure_phase_i import planning_inputs
from src.experiments.gate3_closure_phase_k import STRESSES, SELECTED_MARGIN_KW, stress_trajectories
from src.experiments.gate3b_predictive import build_case
from src.experiments.gate3c_comparison import load_case
from src.experiments.gate3gb_feasibility import validate_targets
from src.sim.microgrid_simulator import step

COMPARE=('nominal','load_plus_5pct','combined_5pct')

def state_fields(s):
    return {'soc':float(s.battery.soc),'h2_kg':float(s.h2.m_kg),
            'el_prev_kw':float(s.el.p_prev),'el_on':int(s.el.u_on),
            'fc_prev_kw':float(s.fc.p_prev),'fc_on':int(s.fc.u_on),
            'dg_on':int(s.dg.u_on),'dg_up_count':int(s.dg.up_count),
            'dg_down_count':int(s.dg.down_count)}

def differences(planned_soc,planned_h2,actual_soc,actual_h2):
    a=float(actual_soc)-float(planned_soc)
    b=float(actual_h2)-float(planned_h2)
    return {'soc_error':a,'h2_error_kg':b,'max_state_error':max(abs(a),abs(b)),
            'mismatch_guard_tripped':max(abs(a),abs(b))>1e-3}

def audit(*,offset=5200,targets=(0.,2.),hours=24,horizon=12,soc=.5,
          margin_kw=SELECTED_MARGIN_KW,time_limit=12.,profile='evening_peak',
          out=Path('results/gate3_closure_phase_l')):
    if offset<24 or hours<1 or horizon<1 or time_limit<=0 or margin_kw!=SELECTED_MARGIN_KW:
        raise ValueError('Invalid replay options or Phase J fixed margin changed')
    prm,_=build_case('P4');_,loads,pvs=load_case(profile=profile)
    if offset+hours>len(loads):raise ValueError('Offset outside available input')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[];runs=[]
    for stress in COMPARE:
        scale_l,scale_p=STRESSES[stress]
        sl,sp=stress_trajectories(loads,pvs,scale_l,scale_p)
        for target in targets:
            band=validate_targets(soc,float(target),prm,.005,.25)
            _,state=build_case('P4');reason=None;executed=0
            for t in range(offset,offset+hours):
                prior=state_fields(state);remaining=offset+hours-t
                n=min(horizon,remaining);enforced=remaining<=horizon
                forecast_load,forecast_pv=planning_inputs(sl,sp,t,n,margin_kw)
                try:
                    sol=optimize(state,forecast_load,forecast_pv,prm,time_limit_s=time_limit,
                                 **(band if enforced else {}))
                    if sol.status!='optimal':raise RuntimeError('Solver returned '+sol.status)
                    new_state,led=step(state,float(sl[t]),float(sp[t]),sol.action,prm)
                    planned=sol.planned[0]
                    dif=differences(planned['planned_soc'],planned['planned_h2_kg'],
                                    new_state.battery.soc,new_state.h2.m_kg)
                    row={'stress':stress,'target_h2_kg':float(target),'step_index':t,
                         'relative_hour':t-offset,'solver_status':sol.status,
                         'load_realized_kw':float(sl[t]),'pv_realized_kw':float(sp[t]),
                         'load_forecast_current_kw':float(forecast_load[0]),
                         'pv_forecast_current_kw':float(forecast_pv[0]),
                         'terminal_enforced':enforced,
                         **{'prior_'+k:v for k,v in prior.items()},
                         'planned_soc':float(planned['planned_soc']),
                         'planned_h2_kg':float(planned['planned_h2_kg']),
                         'planned_unserved_kw':float(planned['predicted_unserved_kw']),
                         'executed_soc':float(new_state.battery.soc),
                         'executed_h2_kg':float(new_state.h2.m_kg),
                         **dif,
                         **{'action_'+k:float(v) for k,v in sol.action.items() if isinstance(v,(int,float))},
                         **{'ledger_'+k:float(v) for k,v in led.items() if isinstance(v,(int,float))},
                         **{'next_'+k:v for k,v in state_fields(new_state).items()}}
                    rows.append(row)
                    if abs(led['p_balance_error_kw'])>1e-6:
                        reason='Power balance failed';break
                    if dif['mismatch_guard_tripped']:
                        reason='Large model/plant state mismatch';break
                    state=new_state;executed+=1
                except (ArithmeticError,RuntimeError,ValueError) as e:
                    reason=str(e);break
            runs.append({'stress':stress,'target_h2_kg':float(target),
                         'accepted_steps':executed,'failure_step':None if reason is None else t,
                         'failure_message':reason})
    frame=pd.DataFrame(rows);frame.to_csv(out/'transition_audit.csv',index=False)
    pd.DataFrame(runs).to_csv(out/'scenario_comparison.csv',index=False)
    trigger=frame[frame.mismatch_guard_tripped] if not frame.empty else frame
    digest={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in (
        'src/controllers/milp_deterministic.py','src/sim/microgrid_simulator.py',
        'src/experiments/gate3_closure_phase_i.py','src/experiments/gate3_closure_phase_k.py')}
    result={'status':'GATE3_PHASE_L_READ_ONLY_STATE_TRANSITION_AUDIT',
            'decision':'DIAGNOSIS_ONLY_GATE3_REMAINS_OPEN','offset':offset,
            'margin_kw':margin_kw,'targets':list(map(float,targets)),
            'scenarios':list(COMPARE),'recorded_transitions':len(frame),
            'guard_trigger_count':len(trigger),
            'guard_triggers':trigger[['stress','target_h2_kg','step_index','soc_error','h2_error_kg','max_state_error']].to_dict('records') if len(trigger) else [],
            'runs':runs,'source_sha256':digest,'production_changed':False,
            'solver_tolerances_changed':False,'hard_terminals_relaxed':False,
            'limitations':'Read-only deterministic synthetic replay. A state mismatch is not by itself an energy inadequacy proof.'}
    (out/'gate3_closure_phase_l_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--offset',type=int,default=5200)
    p.add_argument('--targets',type=float,nargs='+',default=[0.,2.])
    p.add_argument('--hours',type=int,default=24);p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--soc',type=float,default=.5);p.add_argument('--margin-kw',type=float,default=SELECTED_MARGIN_KW)
    p.add_argument('--time-limit',type=float,default=12.);p.add_argument('--profile',default='evening_peak')
    p.add_argument('--out',type=Path,default=Path('results/gate3_closure_phase_l'))
    audit(**vars(p.parse_args()))
if __name__=='__main__':main()
