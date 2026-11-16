"""Battery energy-limited power model for the supervisory dispatch timescale."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class BatteryParams:
    e_kwh: float
    p_kw: float
    soc_min: float
    soc_max: float
    eta_ch: float
    eta_dis: float


@dataclass
class BatteryState:
    soc: float


def feasible_charge_kw(state: BatteryState, dt_h: float, prm: BatteryParams) -> float:
    """Upper power bound that cannot overfill the battery during one interval."""
    return min(prm.p_kw, max(0.0, (prm.soc_max - state.soc) * prm.e_kwh / (prm.eta_ch * dt_h)))


def feasible_discharge_kw(state: BatteryState, dt_h: float, prm: BatteryParams) -> float:
    """Upper delivered AC-power bound that cannot violate the SOC floor."""
    return min(prm.p_kw, max(0.0, (state.soc - prm.soc_min) * prm.e_kwh * prm.eta_dis / dt_h))


def step(state: BatteryState, p_ch_kw: float, p_dis_kw: float, dt_h: float, prm: BatteryParams) -> BatteryState:
    """Integrate *already feasible* executed commands; never hide errors by clipping.

    The simulator enforces charge/discharge feasibility before calling this function.
    Direct callers receive an error if commands would cause an invalid SOC.
    """
    if p_ch_kw < -1e-9 or p_dis_kw < -1e-9 or p_ch_kw > 1e-9 and p_dis_kw > 1e-9:
        raise ValueError('Battery charge and discharge must be non-negative and mutually exclusive')
    if p_ch_kw > feasible_charge_kw(state, dt_h, prm) + 1e-8 or p_dis_kw > feasible_discharge_kw(state, dt_h, prm) + 1e-8:
        raise ValueError('Battery command exceeds power or available-energy limits')
    nxt = state.soc + (prm.eta_ch * p_ch_kw - p_dis_kw / prm.eta_dis) * dt_h / prm.e_kwh
    if not prm.soc_min - 1e-9 <= nxt <= prm.soc_max + 1e-9:
        raise ValueError('Battery state transition violates SOC limits')
    return BatteryState(soc=max(prm.soc_min, min(prm.soc_max, nxt)))  # roundoff only


def throughput_kwh(p_ch_kw: float, p_dis_kw: float, dt_h: float) -> float:
    return (max(0.0, p_ch_kw) + max(0.0, p_dis_kw)) * dt_h
