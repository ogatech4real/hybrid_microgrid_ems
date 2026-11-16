"""G3A: exact deterministic finite-horizon MILP with lexicographic objectives.

Decision space contains physical power commands, converter/diesel commitment,
battery direction, hydrogen inventory and generator min-up/min-down commitments.
Not stochastic MPC. Forecast sequences must come from an explicit forecast policy.
The first decision is independently executed by the Gate-1 physical simulator.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from typing import Sequence
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix
from ..sim.microgrid_simulator import MicrogridParams, MicrogridState, validate


@dataclass
class MILPResult:
    action: dict
    status: str
    primary_unserved_kwh: float
    secondary_fuel_l: float
    horizon_steps: int
    planned: list[dict]
    primary_message: str
    secondary_message: str
    primary_mip_gap: float | None = None
    secondary_mip_gap: float | None = None
    terminal_soc_shortfall_kwh: float = 0.0
    terminal_h2_shortfall_kg: float = 0.0
    hard_terminal_enforced: bool = False


class _LP:
    def __init__(self):
        self.names=[];self.lb=[];self.ub=[];self.integer=[];self.rows=[]
    def var(self,name,lo=0.,hi=np.inf,binary=False):
        i=len(self.names);self.names.append(name);self.lb.append(lo);self.ub.append(1. if binary else hi);self.integer.append(int(binary));return i
    def row(self,coeff,lo=-np.inf,hi=np.inf):
        self.rows.append((coeff,lo,hi))
    def solve(self,objective, time_limit):
        mat=lil_matrix((len(self.rows),len(self.names)))
        for r,(terms,_,_) in enumerate(self.rows):
            for ix,value in terms.items():
                if value:mat[r,ix]=value
        b=np.array([x[1] for x in self.rows]); u=np.array([x[2] for x in self.rows]);
        opts={'time_limit':float(time_limit),'mip_rel_gap':1e-8}
        return milp(c=objective,integrality=np.asarray(self.integer),bounds=Bounds(self.lb,self.ub),constraints=LinearConstraint(mat.tocsr(),b,u),options=opts)


def optimize(state:MicrogridState, loads_kw:Sequence[float], pv_kw:Sequence[float],
             prm:MicrogridParams, *, time_limit_s:float=20., reliability_tolerance_kwh:float=1e-5,
             terminal_soc_target:float|None=None, terminal_h2_target_kg:float|None=None,
             terminal_battery_penalty_l_per_kwh:float=0.32,
             terminal_h2_penalty_l_per_kg:float=4.0,
             hard_terminal_soc_floor:float|None=None,
             hard_terminal_h2_floor_kg:float|None=None,
             hard_terminal_soc_ceiling:float|None=None,
             hard_terminal_h2_ceiling_kg:float|None=None)->MILPResult:
    """Solve twice; secondary objective is constrained by proven primary optimum.

    Start/shutdown of converters exempt from on-on ramp, consistent with plant.
    PV curtailment can absorb excess renewables; non-PV dump handles diesel min-load.
    There is no terminal SOC/H2 target (finite horizon); users must test terminal effect.
    """
    validate(prm,state)
    load=np.asarray(loads_kw,dtype=float); pv=np.asarray(pv_kw,dtype=float)
    if load.ndim!=1 or pv.ndim!=1 or len(load)==0 or len(load)!=len(pv) or not(np.isfinite(load).all() and np.isfinite(pv).all()) or (load<0).any() or (pv<0).any():
        raise ValueError('Forecasts must be equally sized nonempty nonnegative finite one-dimensional arrays')
    if time_limit_s<=0 or reliability_tolerance_kwh<0:raise ValueError('Invalid solver controls')
    if terminal_soc_target is not None and not(prm.battery.soc_min <= terminal_soc_target <= prm.battery.soc_max):
        raise ValueError('Terminal SOC target outside operating bounds')
    if terminal_h2_target_kg is not None and not(0 <= terminal_h2_target_kg <= prm.hydrogen.tank_kg):
        raise ValueError('Terminal hydrogen target outside tank bounds')
    if hard_terminal_soc_floor is not None and not(prm.battery.soc_min<=hard_terminal_soc_floor<=prm.battery.soc_max):
        raise ValueError('Hard terminal SOC floor outside battery bounds')
    if hard_terminal_h2_floor_kg is not None and not(0<=hard_terminal_h2_floor_kg<=prm.hydrogen.tank_kg):
        raise ValueError('Hard terminal hydrogen floor outside tank capacity')
    if hard_terminal_soc_ceiling is not None and not(prm.battery.soc_min<=hard_terminal_soc_ceiling<=prm.battery.soc_max):
        raise ValueError('Hard terminal SOC ceiling outside battery bounds')
    if hard_terminal_h2_ceiling_kg is not None and not(0<=hard_terminal_h2_ceiling_kg<=prm.hydrogen.tank_kg):
        raise ValueError('Hard terminal hydrogen ceiling outside tank capacity')
    if (hard_terminal_soc_floor is not None and hard_terminal_soc_ceiling is not None and
            hard_terminal_soc_floor>hard_terminal_soc_ceiling):
        raise ValueError('Inverted SOC band')
    if (hard_terminal_h2_floor_kg is not None and hard_terminal_h2_ceiling_kg is not None and
            hard_terminal_h2_floor_kg>hard_terminal_h2_ceiling_kg):
        raise ValueError('Inverted hydrogen band')
    if terminal_battery_penalty_l_per_kwh<0 or terminal_h2_penalty_l_per_kg<0:
        raise ValueError('Terminal penalties must be non-negative')
    n=len(load); dt=prm.dt_h; model=_LP(); ts=[]
    E=prm.battery.e_kwh; bp=prm.battery.p_kw; smin=prm.battery.soc_min; smax=prm.battery.soc_max
    el=prm.electrolyzer; fc=prm.fuelcell; dg=prm.diesel; h2=prm.hydrogen
    hprod=el.eta/h2.lhv_kwh_per_kg
    hcons=1/(fc.eta*h2.lhv_kwh_per_kg)
    comp_slope=el.aux_alpha_kw_per_kgph*hprod
    for t in range(n):
        v={}
        def put(k,lo=0,hi=np.inf,binary=False):v[k]=model.var(f'{k}[{t}]',lo,hi,binary)
        put('ch',hi=bp);put('dis',hi=bp);put('bdir',binary=True)
        put('soc',lo=smin,hi=smax)
        put('el',hi=el.p_kw_max);put('ue',binary=True)
        put('fc',hi=fc.p_kw_max);put('uf',binary=True)
        put('h2',hi=h2.tank_kg)
        put('dg',hi=dg.p_kw_max);put('ud',binary=True)
        put('start',binary=True);put('stop',binary=True)
        put('shed',hi=float(load[t]));put('curt',hi=float(pv[t]));put('dump',hi=max(1.,dg.p_kw_max+fc.p_kw_max))
        ts.append(v)
        # Battery direction: bdir=1 => charging only
        model.row({v['ch']:1,v['bdir']:-bp},hi=0)
        model.row({v['dis']:1,v['bdir']:bp},hi=bp)
        # SOC transition
        prev_soc=ts[t-1]['soc'] if t else None
        terms={v['soc']:E,v['ch']:-dt*prm.battery.eta_ch,v['dis']:dt/prm.battery.eta_dis}
        if prev_soc is not None:terms[prev_soc]=-E
        model.row(terms,lo=0 if t else E*state.battery.soc,hi=0 if t else E*state.battery.soc)
        # Converter commitment, mutual exclusion and hydrogen inventory
        model.row({v['el']:1,v['ue']:-el.p_kw_max},hi=0)
        model.row({v['el']:1,v['ue']:-el.p_kw_min},lo=0)
        model.row({v['fc']:1,v['uf']:-fc.p_kw_max},hi=0)
        model.row({v['fc']:1,v['uf']:-fc.p_kw_min},lo=0)
        model.row({v['ue']:1,v['uf']:1},hi=1)
        ht={v['h2']:1,v['el']:-dt*hprod,v['fc']:dt*hcons}
        if t:ht[ts[t-1]['h2']]=-1
        model.row(ht,lo=0 if t else state.h2.m_kg,hi=0 if t else state.h2.m_kg)
        # Converter on-on ramp limits with startup/shutdown exemption, big-M.
        for power,key,limit,previous_power,previous_on in (
            ('el','ue',el.ramp_kw_per_step,state.el.p_prev,state.el.u_on),
            ('fc','uf',fc.ramp_kw_per_step,state.fc.p_prev,state.fc.u_on)):
            p=v[power]; u=v[key]; M=(el.p_kw_max if power=='el' else fc.p_kw_max)
            if t:
                pp=ts[t-1][power]; pu=ts[t-1][key]
                model.row({p:1,pp:-1,u:M,pu:M},hi=limit+2*M)
                model.row({pp:1,p:-1,u:M,pu:M},hi=limit+2*M)
            elif previous_on:
                model.row({p:1,u:M},hi=previous_power+limit+M)
                model.row({p:-1,u:M},hi=limit+M-previous_power)
        # Diesel commitment and transition indicators
        model.row({v['dg']:1,v['ud']:-dg.p_kw_max},hi=0)
        model.row({v['dg']:1,v['ud']:-dg.p_kw_min},lo=0)
        prev_on=ts[t-1]['ud'] if t else None
        if prev_on is not None:
            model.row({v['ud']:1,prev_on:-1,v['start']:-1,v['stop']:1},lo=0,hi=0)
        else:
            model.row({v['ud']:1,v['start']:-1,v['stop']:1},lo=state.dg.u_on,hi=state.dg.u_on)
        model.row({v['start']:1,v['stop']:1},hi=1)
        # Min up/down windows (each start/stop enforces subsequent commitments)
        for j in range(t,min(n,t+dg.min_up_steps)):
            # add at t's future vars once future ones exist below
            pass
        # Electric bus balance: PV + dis + FC + DG + shed = load + ch + EL + aux + curt + dump
        model.row({v['dis']:1,v['fc']:1,v['dg']:1,v['shed']:1,v['ch']:-1,
                   v['el']:-(1+comp_slope),v['ue']:-el.aux_beta_kw,
                   v['curt']:-1,v['dump']:-1},lo=float(load[t]-pv[t]),hi=float(load[t]-pv[t]))
    for t,v in enumerate(ts):
        for j in range(t,min(n,t+dg.min_up_steps)):
            model.row({ts[j]['ud']:1,v['start']:-1},lo=0)
        for j in range(t,min(n,t+dg.min_down_steps)):
            model.row({ts[j]['ud']:1,v['stop']:1},hi=1)
    # Gate 3D: hard terminal reserve floors are genuine MILP constraints.
    # They are imposed before stage-one reliability, and may be infeasible.
    # Caller must record any relaxation rather than silently changing policy.
    if hard_terminal_soc_floor is not None:
        model.row({ts[-1]['soc']:1},lo=hard_terminal_soc_floor)
    if hard_terminal_h2_floor_kg is not None:
        model.row({ts[-1]['h2']:1},lo=hard_terminal_h2_floor_kg)
    if hard_terminal_soc_ceiling is not None:
        model.row({ts[-1]['soc']:1},hi=hard_terminal_soc_ceiling)
    if hard_terminal_h2_ceiling_kg is not None:
        model.row({ts[-1]['h2']:1},hi=hard_terminal_h2_ceiling_kg)
    # Prior inherited diesel on/off min-time locks.
    if state.dg.u_on and state.dg.up_count < dg.min_up_steps:
        for j in range(min(n,dg.min_up_steps-state.dg.up_count)):
            model.row({ts[j]['ud']:1},lo=1,hi=1)
    if not state.dg.u_on and state.dg.down_count < dg.min_down_steps:
        for j in range(min(n,dg.min_down_steps-state.dg.down_count)):
            model.row({ts[j]['ud']:1},lo=0,hi=0)
    objective=np.zeros(len(model.names))
    for v in ts: objective[v['shed']]=dt
    first=model.solve(objective,time_limit_s)
    if first.x is None or first.status!=0:
        raise RuntimeError(f'Primary reliability MILP not certified optimal: {first.message}')
    best=float(np.dot(objective,first.x))
    model.row({v['shed']:dt for v in ts},hi=best+reliability_tolerance_kwh)
    # Soft terminal-shortfall variables are added AFTER certifying the primary
    # reliability optimum. Thus target infeasibility cannot force load shedding.
    terminal_variables={}
    if terminal_soc_target is not None:
        ix=model.var('terminal_soc_shortfall_kwh',lo=0)
        model.row({ts[-1]['soc']:E,ix:1},lo=E*terminal_soc_target)
        terminal_variables['battery']=ix
    if terminal_h2_target_kg is not None:
        ix=model.var('terminal_h2_shortfall_kg',lo=0)
        model.row({ts[-1]['h2']:1,ix:1},lo=terminal_h2_target_kg)
        terminal_variables['h2']=ix
    secondary=np.zeros(len(model.names))
    if 'battery' in terminal_variables:
        secondary[terminal_variables['battery']]=terminal_battery_penalty_l_per_kwh
    if 'h2' in terminal_variables:
        secondary[terminal_variables['h2']]=terminal_h2_penalty_l_per_kg
    for v in ts:
        secondary[v['dg']]=dt*dg.fuel_phi1_lph_per_kw
        secondary[v['ud']]=dt*dg.fuel_phi0_lph
        # Small deterministic tie-break to discourage gratuitous equipment cycles and dump
        secondary[v['ch']]=1e-6*dt
        secondary[v['dis']]=1e-6*dt
        secondary[v['el']]=1e-6*dt
        secondary[v['fc']]=1e-6*dt
        secondary[v['dump']]=1e-7*dt
    second=model.solve(secondary,time_limit_s)
    if second.x is None or second.status!=0:
        raise RuntimeError(f'Secondary fuel MILP not certified optimal: {second.message}')
    x=second.x
    plan=[]
    for v in ts:
        def get(k):return float(x[v[k]])
        plan.append({'p_bat_ch_kw':max(0.,get('ch')),'p_bat_dis_kw':max(0.,get('dis')),
                     'p_el_kw':max(0.,get('el')),'u_el':int(round(get('ue'))),
                     'p_fc_kw':max(0.,get('fc')),'u_fc':int(round(get('uf'))),
                     'p_dg_kw':max(0.,get('dg')),'u_dg':int(round(get('ud'))),
                     'predicted_unserved_kw':max(0.,get('shed')),
                     'planned_soc':get('soc'),'planned_h2_kg':get('h2')})
    return MILPResult(action={k:plan[0][k] for k in ('p_bat_ch_kw','p_bat_dis_kw','p_el_kw','u_el','p_fc_kw','u_fc','p_dg_kw','u_dg')},status='optimal',
                      primary_unserved_kwh=best,secondary_fuel_l=float(sum(dt*(dg.fuel_phi0_lph*round(x[v['ud']])+dg.fuel_phi1_lph_per_kw*x[v['dg']]) for v in ts)),
                      horizon_steps=n,planned=plan,primary_message=str(first.message),secondary_message=str(second.message),
                      primary_mip_gap=float(getattr(first,'mip_gap',0) or 0),
                      secondary_mip_gap=float(getattr(second,'mip_gap',0) or 0),
                      terminal_soc_shortfall_kwh=float(x[terminal_variables['battery']]) if 'battery' in terminal_variables else 0.,
                      terminal_h2_shortfall_kg=float(x[terminal_variables['h2']]) if 'h2' in terminal_variables else 0.,
                      hard_terminal_enforced=any(v is not None for v in (hard_terminal_soc_floor,hard_terminal_h2_floor_kg,hard_terminal_soc_ceiling,hard_terminal_h2_ceiling_kg)))
