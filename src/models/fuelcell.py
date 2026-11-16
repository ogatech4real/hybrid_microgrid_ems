"""Steady-state hydrogen fuel cell with on-on ramp limits."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class FuelCellParams:
    p_kw_max: float
    p_kw_min: float
    ramp_kw_per_step: float
    eta: float
    start_penalty: float
    ramp_penalty: float


@dataclass
class FuelCellState:
    u_on: int
    p_prev: float


def enforce(p_kw: float, u_on: int, prev: float, prm: FuelCellParams, *, was_on: bool | None = None) -> tuple[float, int]:
    """Normal on-on ramps enforced; startup and shutdown exempt at this timescale."""
    if not u_on or prm.p_kw_max == 0:
        return 0.0, 0
    cap_lo = prm.p_kw_min
    cap_hi = prm.p_kw_max
    if was_on if was_on is not None else prev > 0.0:
        cap_lo = max(cap_lo, prev - prm.ramp_kw_per_step)
        cap_hi = min(cap_hi, prev + prm.ramp_kw_per_step)
    if cap_lo > cap_hi + 1e-9:
        return 0.0, 0
    return max(cap_lo, min(cap_hi, max(0.0, p_kw))), 1


def h2_cons_kgph(p_fc_kw: float, prm: FuelCellParams, lhv_kwh_per_kg: float) -> float:
    return max(0.0, p_fc_kw) / (prm.eta * lhv_kwh_per_kg)


def stress(u_on: int, u_prev: int, p: float, p_prev: float, prm: FuelCellParams) -> float:
    return prm.start_penalty * abs(u_on-u_prev) + prm.ramp_penalty * abs(p-p_prev)
