from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any

from ..sim.microgrid_simulator import MicrogridParams, MicrogridState


@dataclass
class RuleBasedConfig:
    soc_lo: float = 0.25
    soc_hi: float = 0.85
    h2_reserve_kg: float = 10.0


def _battery_discharge_cap_kw(st: MicrogridState, prm: MicrogridParams, reserve_soc: float) -> float:
    reserve_soc = max(prm.battery.soc_min, min(prm.battery.soc_max, reserve_soc))
    avail_kwh = max(0.0, (st.battery.soc - reserve_soc) * prm.battery.e_kwh * prm.battery.eta_dis)
    if prm.dt_h <= 0:
        return 0.0
    return min(prm.battery.p_kw, avail_kwh / prm.dt_h)


def _battery_charge_cap_kw(st: MicrogridState, prm: MicrogridParams, target_soc: float) -> float:
    target_soc = max(prm.battery.soc_min, min(prm.battery.soc_max, target_soc))
    headroom_kwh = max(0.0, (target_soc - st.battery.soc) * prm.battery.e_kwh / prm.battery.eta_ch)
    if prm.dt_h <= 0:
        return 0.0
    return min(prm.battery.p_kw, headroom_kwh / prm.dt_h)


def _fuelcell_cap_kw(st: MicrogridState, prm: MicrogridParams, reserve_kg: float) -> float:
    reserve_kg = max(0.0, min(prm.hydrogen.tank_kg, reserve_kg))
    usable_kg = max(0.0, st.h2.m_kg - reserve_kg)
    usable_kwh = usable_kg * prm.hydrogen.lhv_kwh_per_kg * prm.fuelcell.eta
    if prm.dt_h <= 0:
        return 0.0
    cap = min(prm.fuelcell.p_kw_max, usable_kwh / prm.dt_h)
    if cap < prm.fuelcell.p_kw_min:
        return 0.0
    return cap


def _electrolyzer_cap_kw(st: MicrogridState, prm: MicrogridParams) -> float:
    headroom_kg = max(0.0, prm.hydrogen.tank_kg - st.h2.m_kg)
    if prm.dt_h <= 0 or prm.electrolyzer.eta <= 0:
        return 0.0
    cap_by_tank = headroom_kg * prm.hydrogen.lhv_kwh_per_kg / (prm.electrolyzer.eta * prm.dt_h)
    cap = min(prm.electrolyzer.p_kw_max, cap_by_tank)
    if cap < prm.electrolyzer.p_kw_min:
        return 0.0
    return cap


def decide(
    st: MicrogridState,
    load_kw: float,
    pv_kw: float,
    prm: MicrogridParams,
    cfg: RuleBasedConfig,
) -> Dict[str, Any]:
    net = float(load_kw - pv_kw)

    a = {
        "p_bat_ch_kw": 0.0,
        "p_bat_dis_kw": 0.0,
        "u_el": 0,
        "p_el_kw": 0.0,
        "u_fc": 0,
        "p_fc_kw": 0.0,
        "u_dg": 0,
        "p_dg_kw": 0.0,
    }

    # Surplus case
    if net <= 0.0:
        surplus = -net

        # Charge battery first up to soc_hi
        p_bch_cap = _battery_charge_cap_kw(st, prm, cfg.soc_hi)
        p_bch = min(surplus, p_bch_cap)
        a["p_bat_ch_kw"] = float(p_bch)
        surplus -= p_bch

        # Then electrolyzer
        p_el_cap = _electrolyzer_cap_kw(st, prm)
        if surplus > 1e-9 and p_el_cap > 0.0:
            p_el = min(surplus, p_el_cap)
            if p_el >= prm.electrolyzer.p_kw_min:
                a["u_el"] = 1
                a["p_el_kw"] = float(p_el)

        return a

    # Deficit case
    deficit = net

    # Battery first, but only above soc_lo
    p_bdis_cap = _battery_discharge_cap_kw(st, prm, cfg.soc_lo)
    p_bdis = min(deficit, p_bdis_cap)
    a["p_bat_dis_kw"] = float(p_bdis)
    deficit -= p_bdis

    # Fuel cell next, but only above hydrogen reserve
    p_fc_cap = _fuelcell_cap_kw(st, prm, cfg.h2_reserve_kg)
    if deficit > 1e-9 and p_fc_cap > 0.0:
        p_fc = min(deficit, p_fc_cap)
        if p_fc >= prm.fuelcell.p_kw_min:
            a["u_fc"] = 1
            a["p_fc_kw"] = float(p_fc)
            deficit -= p_fc

    # Diesel last resort
    if deficit > 1e-9:
        a["u_dg"] = 1
        a["p_dg_kw"] = float(min(deficit, prm.diesel.p_kw_max))

    return a