"""Gate 1: independent, physically constrained supervisory plant simulator.

The simulator executes requested dispatch, subject to hardware/energy constraints.
It never silently creates battery or hydrogen energy. It does NOT optimise,
automatically start diesel, or claim to simulate voltage/frequency transients.

Dispatch reconciliation: unserved *community* demand is calculated only after
reducing discretionary electrolyser operation and battery charging. Unexpected
surplus is split into AVAILABLE-PV curtailment and non-PV dump/spill. Battery
and hydrogen updates are computed from EXECUTED (rather than requested) flows.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Dict

from ..models import battery, hydrogen, electrolyzer, fuelcell, diesel

TOL = 1e-8


@dataclass
class MicrogridParams:
    dt_h: float
    battery: battery.BatteryParams
    hydrogen: hydrogen.HydrogenParams
    electrolyzer: electrolyzer.ElectrolyzerParams
    fuelcell: fuelcell.FuelCellParams
    diesel: diesel.DieselParams


@dataclass
class MicrogridState:
    battery: battery.BatteryState
    h2: hydrogen.HydrogenState
    el: electrolyzer.ElectrolyzerState
    fc: fuelcell.FuelCellState
    dg: diesel.DieselState


def _number(value: Any, label: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{label} must be numeric') from exc
    if not isfinite(v):
        raise ValueError(f'{label} must be finite')
    return v


def _command(action: Dict[str, Any], key: str) -> float:
    v = _number(action.get(key, 0.0), key)
    if v < 0.0:
        raise ValueError(f'{key} must be non-negative')
    return v


def _binary(action: Dict[str, Any], key: str) -> int:
    v = _number(action.get(key, 0), key)
    if v not in (0.0, 1.0):
        raise ValueError(f'{key} must be binary (0 or 1)')
    return int(v)


def validate(prm: MicrogridParams, state: MicrogridState) -> None:
    """Reject invalid parameters and states before any transition is calculated."""
    values = {
        'dt_h': prm.dt_h, 'battery.e_kwh': prm.battery.e_kwh,
        'battery.p_kw': prm.battery.p_kw, 'battery.soc_min': prm.battery.soc_min,
        'battery.soc_max': prm.battery.soc_max, 'battery.eta_ch': prm.battery.eta_ch,
        'battery.eta_dis': prm.battery.eta_dis,
        'hydrogen.lhv_kwh_per_kg': prm.hydrogen.lhv_kwh_per_kg,
        'hydrogen.tank_kg': prm.hydrogen.tank_kg,
        'electrolyzer.p_kw_max': prm.electrolyzer.p_kw_max,
        'electrolyzer.p_kw_min': prm.electrolyzer.p_kw_min,
        'electrolyzer.ramp_kw_per_step': prm.electrolyzer.ramp_kw_per_step,
        'electrolyzer.eta': prm.electrolyzer.eta,
        'electrolyzer.aux_alpha_kw_per_kgph': prm.electrolyzer.aux_alpha_kw_per_kgph,
        'electrolyzer.aux_beta_kw': prm.electrolyzer.aux_beta_kw,
        'fuelcell.p_kw_max': prm.fuelcell.p_kw_max,
        'fuelcell.p_kw_min': prm.fuelcell.p_kw_min,
        'fuelcell.ramp_kw_per_step': prm.fuelcell.ramp_kw_per_step,
        'fuelcell.eta': prm.fuelcell.eta,
        'diesel.p_kw_max': prm.diesel.p_kw_max,
        'diesel.p_kw_min': prm.diesel.p_kw_min,
        'diesel.fuel_phi0_lph': prm.diesel.fuel_phi0_lph,
        'diesel.fuel_phi1_lph_per_kw': prm.diesel.fuel_phi1_lph_per_kw,
    }
    for key, value in values.items():
        _number(value, key)
    strictly_positive = (
        'dt_h', 'battery.e_kwh', 'battery.eta_ch', 'battery.eta_dis',
        'hydrogen.lhv_kwh_per_kg', 'electrolyzer.eta', 'fuelcell.eta',
    )
    for key in strictly_positive:
        if values[key] <= 0:
            raise ValueError(f'{key} must be positive')
    for key, v in values.items():
        if key not in strictly_positive and v < 0:
            raise ValueError(f'{key} must be non-negative')
    if not (0 <= prm.battery.soc_min < prm.battery.soc_max <= 1):
        raise ValueError('Battery SOC bounds must satisfy 0 <= min < max <= 1')
    if not (0 < prm.battery.eta_ch <= 1 and 0 < prm.battery.eta_dis <= 1):
        raise ValueError('Battery efficiencies must be in (0, 1]')
    if not (0 < prm.electrolyzer.eta <= 1 and 0 < prm.fuelcell.eta <= 1):
        raise ValueError('Hydrogen-conversion efficiencies must be in (0, 1]')
    for name, lo, hi in (
        ('electrolyzer', prm.electrolyzer.p_kw_min, prm.electrolyzer.p_kw_max),
        ('fuelcell', prm.fuelcell.p_kw_min, prm.fuelcell.p_kw_max),
        ('diesel', prm.diesel.p_kw_min, prm.diesel.p_kw_max),
    ):
        if hi < 0 or lo > hi or (hi == 0 and lo != 0):
            raise ValueError(f'{name} min/max rating invalid')
    if not (isinstance(prm.diesel.min_up_steps, int) and isinstance(prm.diesel.min_down_steps, int)
            and prm.diesel.min_up_steps >= 0 and prm.diesel.min_down_steps >= 0):
        raise ValueError('Diesel minimum uptime/downtime must be non-negative integers')
    soc = _number(state.battery.soc, 'state.soc')
    m = _number(state.h2.m_kg, 'state.h2.m_kg')
    if not (prm.battery.soc_min - TOL <= soc <= prm.battery.soc_max + TOL):
        raise ValueError('Initial SOC out of operating bounds')
    if not (-TOL <= m <= prm.hydrogen.tank_kg + TOL):
        raise ValueError('Initial hydrogen inventory out of tank bounds')
    for label, u, prev, bound in (
        ('electrolyzer', state.el.u_on, state.el.p_prev, prm.electrolyzer.p_kw_max),
        ('fuelcell', state.fc.u_on, state.fc.p_prev, prm.fuelcell.p_kw_max),
    ):
        if u not in (0, 1):
            raise ValueError(f'Invalid {label} prior commitment')
        v = _number(prev, f'{label}.p_prev')
        if not (0 <= v <= bound + TOL) or (not u and abs(v) > TOL):
            raise ValueError(f'Invalid {label} previous output state')
    if state.dg.u_on not in (0, 1) or state.dg.up_count < 0 or state.dg.down_count < 0:
        raise ValueError('Invalid diesel prior commitment state')


def step(state: MicrogridState, load_kw: float, pv_kw: float,
         action: Dict[str, Any], prm: MicrogridParams) -> tuple[MicrogridState, Dict[str, float]]:
    """Execute one interval and return next state and independently balanced ledger.

    Dispatch requested by the controller may be limited by physically available
    energy. The simulator sheds discretionary EL/charge demand before curtailing
    community demand, but never silently adds battery/FC/diesel production.
    """
    validate(prm, state)
    load = _number(load_kw, 'load_kw')
    pv = _number(pv_kw, 'pv_kw')
    if load < 0 or pv < 0:
        raise ValueError('Load and available PV cannot be negative')
    if not isinstance(action, dict):
        raise TypeError('Controller action must be a dictionary')

    dt = prm.dt_h
    request_ch = _command(action, 'p_bat_ch_kw')
    request_dis = _command(action, 'p_bat_dis_kw')
    request_el = _command(action, 'p_el_kw')
    request_fc = _command(action, 'p_fc_kw')
    request_dg = _command(action, 'p_dg_kw')
    u_el = _binary(action, 'u_el')
    u_fc = _binary(action, 'u_fc')
    u_dg_req = _binary(action, 'u_dg')

    # Battery direction selection retains the existing controller-facing policy.
    if request_ch > 0 and request_dis > 0:
        if request_ch >= request_dis:
            request_dis = 0.0
        else:
            request_ch = 0.0
    p_ch = min(request_ch, battery.feasible_charge_kw(state.battery, dt, prm.battery))
    p_dis = min(request_dis, battery.feasible_discharge_kw(state.battery, dt, prm.battery))

    # The two converters are mutually exclusive by model design.
    if u_el and u_fc:
        if request_el >= request_fc:
            u_fc = 0
        else:
            u_el = 0

    # Min up/down time constrains diesel commitment; a committed genset cannot
    # output less than its minimum rating, even if requested power is zero.
    u_dg = diesel.commit(u_dg_req, state.dg, prm.diesel)
    p_dg = diesel.power(request_dg, u_dg, prm.diesel)

    # Execute converters subject to rated limits and on-on ramp limits.
    p_el, u_el = electrolyzer.enforce(request_el, u_el, state.el.p_prev,
                                     prm.electrolyzer, was_on=bool(state.el.u_on))
    p_fc, u_fc = fuelcell.enforce(request_fc, u_fc, state.fc.p_prev,
                                 prm.fuelcell, was_on=bool(state.fc.u_on))

    # Hydrogen feasibility is a POWER bound, not a later state-clipping step.
    # No simultaneous electrolyser / fuel-cell operation in this model.
    if u_el:
        cap = (prm.hydrogen.tank_kg - state.h2.m_kg) * prm.hydrogen.lhv_kwh_per_kg / (prm.electrolyzer.eta * dt)
        if cap + TOL < prm.electrolyzer.p_kw_min:
            p_el, u_el = 0.0, 0
        elif cap < p_el:
            # If tank headroom would require violating a ramp or min-load,
            # shut down instead of silently filling the tank.
            min_on = max(prm.electrolyzer.p_kw_min,
                         state.el.p_prev - prm.electrolyzer.ramp_kw_per_step) if state.el.u_on else prm.electrolyzer.p_kw_min
            p_el, u_el = (cap, 1) if cap + TOL >= min_on else (0.0, 0)
    if u_fc:
        cap = state.h2.m_kg * prm.fuelcell.eta * prm.hydrogen.lhv_kwh_per_kg / dt
        if cap + TOL < prm.fuelcell.p_kw_min:
            p_fc, u_fc = 0.0, 0
        elif cap < p_fc:
            min_on = max(prm.fuelcell.p_kw_min,
                         state.fc.p_prev - prm.fuelcell.ramp_kw_per_step) if state.fc.u_on else prm.fuelcell.p_kw_min
            p_fc, u_fc = (cap, 1) if cap + TOL >= min_on else (0.0, 0)

    def el_aux(power: float, u: int) -> tuple[float, float]:
        rate = electrolyzer.h2_prod_kgph(power, prm.electrolyzer, prm.hydrogen.lhv_kwh_per_kg)
        return rate, electrolyzer.comp_kw(rate, u, prm.electrolyzer)

    h2_prod, p_comp = el_aux(p_el, u_el)
    supply = pv + p_dis + p_fc + p_dg
    discretionary = p_ch + p_el + p_comp

    # Supply community demand first: reduce optional EL operation before charging.
    # This is an explicit conservative safety rule, NOT optimised redispatch.
    if supply + TOL < load + discretionary and u_el:
        required_reduction = load + discretionary - supply
        # Compressor demand has a fixed and a proportional portion.
        slope = 1.0 + prm.electrolyzer.aux_alpha_kw_per_kgph * prm.electrolyzer.eta / prm.hydrogen.lhv_kwh_per_kg
        new_p_el = max(0.0, p_el - required_reduction / slope)
        min_on = max(prm.electrolyzer.p_kw_min,
                     state.el.p_prev - prm.electrolyzer.ramp_kw_per_step) if state.el.u_on else prm.electrolyzer.p_kw_min
        if new_p_el + TOL < min_on:
            p_el, u_el = 0.0, 0
        else:
            p_el = new_p_el
        h2_prod, p_comp = el_aux(p_el, u_el)
        discretionary = p_ch + p_el + p_comp

    if supply + TOL < load + discretionary and p_ch:
        p_ch = max(0.0, p_ch - (load + discretionary - supply))
        discretionary = p_ch + p_el + p_comp

    # PV is curtailed before non-PV excess is assigned to a dump/spill sink.
    # Curtailment is NEVER allowed to exceed available PV.
    balance_excess = supply - load - discretionary
    p_unserved = max(0.0, -balance_excess)
    p_surplus = max(0.0, balance_excess)
    p_pv_curt = min(pv, p_surplus)
    p_dump = max(0.0, p_surplus - p_pv_curt)
    p_pv_used = pv - p_pv_curt
    p_served = load - p_unserved

    # Independent power balance, after curtailment and loss of supply.
    balance_check = (p_pv_used + p_dg + p_fc + p_dis + p_unserved
                     - load - p_ch - p_el - p_comp - p_dump)
    if abs(balance_check) > 1e-7 * max(1.0, load, supply):
        raise ArithmeticError(f'Executed power flows do not balance: {balance_check} kW')

    next_battery = battery.step(state.battery, p_ch, p_dis, dt, prm.battery)
    h2_cons = fuelcell.h2_cons_kgph(p_fc, prm.fuelcell, prm.hydrogen.lhv_kwh_per_kg)
    m_next = state.h2.m_kg + dt * (h2_prod - h2_cons)
    if not -1e-7 <= m_next <= prm.hydrogen.tank_kg + 1e-7:
        raise ArithmeticError('Hydrogen production and consumption violate tank capacity')
    m_next = min(prm.hydrogen.tank_kg, max(0.0, m_next))  # roundoff only

    next_state = MicrogridState(
        battery=next_battery,
        h2=hydrogen.HydrogenState(m_next),
        el=electrolyzer.ElectrolyzerState(u_on=u_el, p_prev=p_el),
        fc=fuelcell.FuelCellState(u_on=u_fc, p_prev=p_fc),
        dg=diesel.step_state(u_dg, state.dg),
    )
    ledger = {
        'load_kw': load, 'pv_kw': pv, 'p_pv_used_kw': p_pv_used,
        'p_pv_curt_kw': p_pv_curt, 'p_dump_kw': p_dump,
        'p_surplus_kw': p_surplus, 'p_served_kw': p_served,
        'p_bat_ch_kw': p_ch, 'p_bat_dis_kw': p_dis,
        'u_el': float(u_el), 'p_el_kw': p_el, 'p_comp_kw': p_comp,
        'u_fc': float(u_fc), 'p_fc_kw': p_fc,
        'u_dg': float(u_dg), 'p_dg_kw': p_dg,
        'p_curt_kw': p_pv_curt,  # legacy alias; *genuine PV* curtailment
        'p_unserved_kw': p_unserved,
        'p_balance_error_kw': balance_check,
        'h2_produced_kg': h2_prod * dt,
        'h2_consumed_kg': h2_cons * dt,
        'soc': next_battery.soc, 'h2_kg': m_next,
        'diesel_fuel_l': diesel.fuel_liters(dt, p_dg, u_dg, prm.diesel),
        'bat_throughput_kwh': battery.throughput_kwh(p_ch, p_dis, dt),
        'el_stress': electrolyzer.stress(u_el, state.el.u_on, p_el, state.el.p_prev, prm.electrolyzer),
        'fc_stress': fuelcell.stress(u_fc, state.fc.u_on, p_fc, state.fc.p_prev, prm.fuelcell),
        'p_bat_ch_requested_kw': request_ch,
        'p_bat_dis_requested_kw': request_dis,
        'p_el_requested_kw': request_el, 'p_fc_requested_kw': request_fc,
        'p_dg_requested_kw': request_dg,
    }
    return next_state, ledger
