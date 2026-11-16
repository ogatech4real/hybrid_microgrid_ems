from __future__ import annotations
from dataclasses import dataclass

@dataclass
class DieselParams:
    p_kw_max: float
    p_kw_min: float
    min_up_steps: int
    min_down_steps: int
    fuel_phi0_lph: float
    fuel_phi1_lph_per_kw: float

@dataclass
class DieselState:
    u_on: int
    up_count: int
    down_count: int

def commit(desired_on: int, st: DieselState, prm: DieselParams) -> int:
    if prm.p_kw_max == 0:
        return 0  # diesel-free plant; start requests cannot energise absent hardware
    if st.u_on == 1 and st.up_count < prm.min_up_steps:
        return 1
    if st.u_on == 0 and st.down_count < prm.min_down_steps:
        return 0
    return 1 if desired_on else 0

def step_state(u_next: int, st: DieselState) -> DieselState:
    if u_next == 1:
        return DieselState(1, st.up_count+1 if st.u_on else 1, 0)
    return DieselState(0, 0, st.down_count+1 if st.u_on==0 else 1)

def power(p_kw: float, u_on: int, prm: DieselParams) -> float:
    if not u_on:
        return 0.0
    return max(prm.p_kw_min, min(prm.p_kw_max, p_kw))

def fuel_liters(dt_h: float, p_kw: float, u_on: int, prm: DieselParams) -> float:
    if not u_on:
        return 0.0
    lph = prm.fuel_phi0_lph + prm.fuel_phi1_lph_per_kw*max(0.0,p_kw)
    return lph*dt_h
