"""Steady-state electrolyser with on-on ramp limits at supervisory time resolution."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class ElectrolyzerParams:
    p_kw_max: float
    p_kw_min: float
    ramp_kw_per_step: float
    eta: float
    aux_alpha_kw_per_kgph: float
    aux_beta_kw: float
    start_penalty: float
    ramp_penalty: float


@dataclass
class ElectrolyzerState:
    u_on: int
    p_prev: float


def enforce(p_kw: float, u_on: int, prev: float, prm: ElectrolyzerParams, *, was_on: bool | None = None) -> tuple[float, int]:
    """Return a feasible operating point or OFF if min power is unreachable.

    Assumption: startup/shutdown transitions are exempt from normal on-on ramping.
    Startup dynamics/auxiliary energy are outside the G1 model. `was_on` is
    explicit when previous output may be zero. In old calls, prev>0 is used.
    """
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


def h2_prod_kgph(p_el_kw: float, prm: ElectrolyzerParams, lhv_kwh_per_kg: float) -> float:
    return prm.eta * max(0.0, p_el_kw) / lhv_kwh_per_kg


def comp_kw(h2_kgph: float, u_on: int, prm: ElectrolyzerParams) -> float:
    return prm.aux_alpha_kw_per_kgph * max(0.0, h2_kgph) + (prm.aux_beta_kw if u_on else 0.0)


def stress(u_on: int, u_prev: int, p: float, p_prev: float, prm: ElectrolyzerParams) -> float:
    return prm.start_penalty * abs(u_on-u_prev) + prm.ramp_penalty * abs(p-p_prev)
