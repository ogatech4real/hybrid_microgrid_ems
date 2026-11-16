from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

from ..sim.microgrid_simulator import MicrogridParams, MicrogridState
from .forecast_scenarios import ScenarioConfig, scenario_forecasts, deficit_quantile


@dataclass
class RiskMPCConfig:
    H: int
    risk_epsilon: float
    w_diesel: float
    w_curt: float
    w_unmet: float
    reserve_quantile: float
    reserve_kwh_per_kw_deficit: float
    scenario: ScenarioConfig

    # Two-stage control knobs
    reserve_soc_base: float = 0.32
    reserve_soc_max: float = 0.60
    h2_reserve_base_kg: float = 4.0
    h2_reserve_max_kg: float = 18.0
    diesel_early_margin_kw: float = 12.0
    diesel_min_loading_kw: float = 20.0
    battery_support_window_steps: int = 4
    fc_support_window_steps: int = 12
    electrolyzer_surplus_threshold_kw: float = 14.0
    target_soc_high: float = 0.58
    target_soc_low: float = 0.38
    target_h2_high_kg: float = 15.0
    target_h2_low_kg: float = 6.0
    hard_unserved_penalty: float = 1.0e6


def _blank_action() -> Dict[str, Any]:
    return {
        "p_bat_ch_kw": 0.0,
        "p_bat_dis_kw": 0.0,
        "u_el": 0,
        "p_el_kw": 0.0,
        "u_fc": 0,
        "p_fc_kw": 0.0,
        "u_dg": 0,
        "p_dg_kw": 0.0,
    }


def _clip(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def _battery_discharge_cap_kw(state: MicrogridState, prm: MicrogridParams, reserve_soc: float) -> float:
    reserve_soc = _clip(reserve_soc, prm.battery.soc_min, prm.battery.soc_max)
    avail_kwh = max(
        0.0,
        (state.battery.soc - reserve_soc) * prm.battery.e_kwh * prm.battery.eta_dis,
    )
    if prm.dt_h <= 0.0:
        return 0.0
    return float(min(prm.battery.p_kw, avail_kwh / prm.dt_h))


def _battery_charge_cap_kw(state: MicrogridState, prm: MicrogridParams, target_soc: float) -> float:
    target_soc = _clip(target_soc, prm.battery.soc_min, prm.battery.soc_max)
    room_kwh = max(
        0.0,
        (target_soc - state.battery.soc) * prm.battery.e_kwh / prm.battery.eta_ch,
    )
    if prm.dt_h <= 0.0:
        return 0.0
    return float(min(prm.battery.p_kw, room_kwh / prm.dt_h))


def _fuelcell_cap_kw(state: MicrogridState, prm: MicrogridParams, reserve_kg: float) -> float:
    reserve_kg = _clip(reserve_kg, 0.0, prm.hydrogen.tank_kg)
    usable_kg = max(0.0, state.h2.m_kg - reserve_kg)
    usable_kwh = usable_kg * prm.hydrogen.lhv_kwh_per_kg * prm.fuelcell.eta
    if prm.dt_h <= 0.0:
        return 0.0
    cap = float(min(prm.fuelcell.p_kw_max, usable_kwh / prm.dt_h))
    return cap if cap >= prm.fuelcell.p_kw_min else 0.0


def _fuelcell_cap_no_reserve_kw(state: MicrogridState, prm: MicrogridParams) -> float:
    return _fuelcell_cap_kw(state, prm, reserve_kg=0.0)


def _electrolyzer_cap_kw(state: MicrogridState, prm: MicrogridParams) -> float:
    headroom_kg = max(0.0, prm.hydrogen.tank_kg - state.h2.m_kg)
    if prm.dt_h <= 0.0 or prm.electrolyzer.eta <= 0.0:
        return 0.0
    cap_by_tank = (
        headroom_kg * prm.hydrogen.lhv_kwh_per_kg / (prm.electrolyzer.eta * prm.dt_h)
    )
    cap = float(min(prm.electrolyzer.p_kw_max, cap_by_tank))
    return cap if cap >= prm.electrolyzer.p_kw_min else 0.0


def _electrolyzer_aux_kw(prm: MicrogridParams, u_el: int, p_el_kw: float) -> float:
    if int(u_el) != 1 or p_el_kw <= 0.0:
        return 0.0
    h2_prod_kgph = (prm.electrolyzer.eta * p_el_kw) / prm.hydrogen.lhv_kwh_per_kg
    return float(
        prm.electrolyzer.aux_alpha_kw_per_kgph * h2_prod_kgph + prm.electrolyzer.aux_beta_kw
    )


def _diesel_fuel_l(prm: MicrogridParams, p_dg_kw: float, u_dg: int) -> float:
    if int(u_dg) != 1 or p_dg_kw <= 0.0:
        return 0.0
    return float(
        (prm.diesel.fuel_phi0_lph + prm.diesel.fuel_phi1_lph_per_kw * p_dg_kw) * prm.dt_h
    )


def _predict_next_soc(
    state: MicrogridState,
    prm: MicrogridParams,
    p_bat_ch_kw: float,
    p_bat_dis_kw: float,
) -> float:
    soc = state.battery.soc + (
        (prm.battery.eta_ch * p_bat_ch_kw) - (p_bat_dis_kw / prm.battery.eta_dis)
    ) * prm.dt_h / prm.battery.e_kwh
    return float(np.clip(soc, prm.battery.soc_min, prm.battery.soc_max))


def _predict_next_h2(
    state: MicrogridState,
    prm: MicrogridParams,
    p_el_kw: float,
    p_fc_kw: float,
) -> float:
    h2_prod = (prm.electrolyzer.eta * p_el_kw / prm.hydrogen.lhv_kwh_per_kg) * prm.dt_h
    h2_cons = (p_fc_kw / (prm.fuelcell.eta * prm.hydrogen.lhv_kwh_per_kg)) * prm.dt_h
    h2 = state.h2.m_kg + h2_prod - h2_cons
    return float(np.clip(h2, 0.0, prm.hydrogen.tank_kg))


def _evaluate_balance(
    prm: MicrogridParams,
    action: Dict[str, Any],
    pv0: float,
    load0: float,
) -> tuple[float, float]:
    p_bch = float(action["p_bat_ch_kw"])
    p_bdis = float(action["p_bat_dis_kw"])
    p_el = float(action["p_el_kw"])
    p_fc = float(action["p_fc_kw"])
    p_dg = float(action["p_dg_kw"])
    p_aux = _electrolyzer_aux_kw(prm, int(action["u_el"]), p_el)

    supply = pv0 + p_bdis + p_fc + p_dg
    demand = load0 + p_bch + p_el + p_aux
    resid = supply - demand
    return max(0.0, resid), max(0.0, -resid)


def _normalize_action(action: Dict[str, Any], prm: MicrogridParams) -> Dict[str, Any]:
    a = _blank_action()
    a.update(action)

    a["p_bat_ch_kw"] = _clip(float(a["p_bat_ch_kw"]), 0.0, prm.battery.p_kw)
    a["p_bat_dis_kw"] = _clip(float(a["p_bat_dis_kw"]), 0.0, prm.battery.p_kw)

    if a["p_bat_ch_kw"] > 0.0 and a["p_bat_dis_kw"] > 0.0:
        if a["p_bat_ch_kw"] >= a["p_bat_dis_kw"]:
            a["p_bat_dis_kw"] = 0.0
        else:
            a["p_bat_ch_kw"] = 0.0

    a["u_el"] = 1 if int(a["u_el"]) == 1 and float(a["p_el_kw"]) > 0.0 else 0
    a["u_fc"] = 1 if int(a["u_fc"]) == 1 and float(a["p_fc_kw"]) > 0.0 else 0
    a["u_dg"] = 1 if int(a["u_dg"]) == 1 and float(a["p_dg_kw"]) > 0.0 else 0

    if a["u_el"] == 1:
        a["p_el_kw"] = _clip(float(a["p_el_kw"]), prm.electrolyzer.p_kw_min, prm.electrolyzer.p_kw_max)
    else:
        a["p_el_kw"] = 0.0

    if a["u_fc"] == 1:
        a["p_fc_kw"] = _clip(float(a["p_fc_kw"]), prm.fuelcell.p_kw_min, prm.fuelcell.p_kw_max)
    else:
        a["p_fc_kw"] = 0.0

    if a["u_dg"] == 1:
        a["p_dg_kw"] = _clip(
            float(a["p_dg_kw"]),
            max(prm.diesel.p_kw_min, 0.0),
            prm.diesel.p_kw_max,
        )
    else:
        a["p_dg_kw"] = 0.0

    if a["u_el"] == 1 and a["u_fc"] == 1:
        if a["p_el_kw"] >= a["p_fc_kw"]:
            a["u_fc"] = 0
            a["p_fc_kw"] = 0.0
        else:
            a["u_el"] = 0
            a["p_el_kw"] = 0.0

    return a


def _risk_features(
    state: MicrogridState,
    prm: MicrogridParams,
    cfg: RiskMPCConfig,
    pv_hat: np.ndarray,
    load_hat: np.ndarray,
) -> Dict[str, float]:
    H = int(min(cfg.H, len(pv_hat), len(load_hat)))
    pv_hat = np.asarray(pv_hat[:H], dtype=float)
    load_hat = np.asarray(load_hat[:H], dtype=float)
    pv_scenarios, load_scenarios = scenario_forecasts(
        pv_hat,
        load_hat,
        cfg.scenario,
    )

    q_deficit_kw = deficit_quantile(
        pv_scenarios,
        load_scenarios,
        cfg.reserve_quantile,
    )

    q_deficit_kw = np.asarray(q_deficit_kw[:H], dtype=float)
    dt_h = float(prm.dt_h)

    short_steps = max(1, min(cfg.battery_support_window_steps, H))
    med_steps = max(1, min(cfg.fc_support_window_steps, H))

    short_deficit_kwh = float(np.sum(q_deficit_kw[:short_steps]) * dt_h)
    med_deficit_kwh = float(np.sum(q_deficit_kw[:med_steps]) * dt_h)
    peak_deficit_kw = float(np.max(q_deficit_kw)) if H > 0 else 0.0
    mean_deficit_kw = float(np.mean(q_deficit_kw)) if H > 0 else 0.0
    total_deficit_kwh = float(np.sum(q_deficit_kw) * dt_h)

    reserve_buffer_kwh = cfg.reserve_kwh_per_kw_deficit * peak_deficit_kw

    return {
        "pv0": float(pv_hat[0]) if H > 0 else 0.0,
        "load0": float(load_hat[0]) if H > 0 else 0.0,
        "short_deficit_kwh": short_deficit_kwh,
        "med_deficit_kwh": med_deficit_kwh,
        "peak_deficit_kw": peak_deficit_kw,
        "mean_deficit_kw": mean_deficit_kw,
        "total_deficit_kwh": total_deficit_kwh,
        "reserve_buffer_kwh": reserve_buffer_kwh,
    }


def _dynamic_reserves(
    state: MicrogridState,
    prm: MicrogridParams,
    cfg: RiskMPCConfig,
    features: Dict[str, float],
) -> tuple[float, float]:
    batt_ref_kwh = max(1.0, 0.30 * prm.battery.e_kwh)
    h2_ref_kwh = max(1.0, 10.0 * prm.fuelcell.p_kw_max * prm.dt_h)

    soc_add = 0.0
    soc_add += 0.20 * min(1.0, features["short_deficit_kwh"] / batt_ref_kwh)
    soc_add += 0.10 * min(1.0, features["reserve_buffer_kwh"] / batt_ref_kwh)

    reserve_soc = _clip(
        cfg.reserve_soc_base + soc_add,
        prm.battery.soc_min,
        min(cfg.reserve_soc_max, prm.battery.soc_max),
    )

    h2_add = 0.0
    h2_add += (cfg.h2_reserve_max_kg - cfg.h2_reserve_base_kg) * min(
        1.0, features["med_deficit_kwh"] / h2_ref_kwh
    )

    reserve_h2 = _clip(
        cfg.h2_reserve_base_kg + h2_add,
        0.0,
        min(cfg.h2_reserve_max_kg, prm.hydrogen.tank_kg),
    )

    if state.battery.soc < cfg.target_soc_low:
        reserve_soc = _clip(
            max(reserve_soc, state.battery.soc - 0.02),
            prm.battery.soc_min,
            min(cfg.reserve_soc_max, prm.battery.soc_max),
        )

    return reserve_soc, reserve_h2


def _diesel_should_start_early(
    state: MicrogridState,
    prm: MicrogridParams,
    cfg: RiskMPCConfig,
    features: Dict[str, float],
    reserve_soc: float,
    reserve_h2: float,
    current_deficit_kw: float,
) -> bool:
    batt_soft = _battery_discharge_cap_kw(state, prm, reserve_soc)
    fc_soft = _fuelcell_cap_kw(state, prm, reserve_h2)
    support_soft = batt_soft + fc_soft

    expected_need = max(
        current_deficit_kw,
        features["peak_deficit_kw"],
        features["mean_deficit_kw"] + 0.5 * features["peak_deficit_kw"],
    )

    if current_deficit_kw > support_soft + cfg.diesel_early_margin_kw:
        return True
    if expected_need > support_soft + cfg.diesel_early_margin_kw:
        return True
    if features["reserve_buffer_kwh"] > 0.20 * prm.battery.e_kwh:
        return True
    if state.h2.m_kg <= reserve_h2 and current_deficit_kw > batt_soft:
        return True
    return False

def _stage1_reliability_repair(
    state: MicrogridState,
    prm: MicrogridParams,
    cfg: RiskMPCConfig,
    pv_hat: np.ndarray,
    load_hat: np.ndarray,
):

    features = _risk_features(state, prm, cfg, pv_hat, load_hat)

    pv0 = features["pv0"]
    load0 = features["load0"]

    deficit = max(load0 - pv0, 0.0)
    surplus = max(pv0 - load0, 0.0)

    reserve_soc, reserve_h2 = _dynamic_reserves(state, prm, cfg, features)

    a = _blank_action()

    # --------------------------------------------------
    # DEFICIT CASE
    # --------------------------------------------------

    if deficit > 0:

        # Battery soft discharge
        batt_cap = _battery_discharge_cap_kw(state, prm, reserve_soc)

        batt_use = min(deficit, batt_cap, 0.5 * prm.battery.p_kw)
        deficit -= batt_use

        # Fuel cell soft dispatch
        fc_cap = _fuelcell_cap_kw(state, prm, reserve_h2)

        fc_use = min(deficit, fc_cap)
        deficit -= fc_use

        # Diesel commitment logic
        diesel_needed = deficit > 0

        diesel_risk_trigger = _diesel_should_start_early(
            state,
            prm,
            cfg,
            features,
            reserve_soc,
            reserve_h2,
            load0 - pv0,
        )

        dg_use = 0

        if diesel_needed or diesel_risk_trigger:

            dg_target = max(
                deficit,
                0.30 * features["peak_deficit_kw"],
            )

            dg_use = max(
                cfg.diesel_min_loading_kw,
                dg_target + cfg.diesel_early_margin_kw,
            )

            dg_use = min(prm.diesel.p_kw_max, dg_use)

        # Re-balance battery if diesel started
        if dg_use > 0:

            served = pv0 + fc_use + dg_use
            batt_use = min(batt_use, max(load0 - served, 0))

        a["p_bat_dis_kw"] = batt_use

        if fc_use > 0:
            a["u_fc"] = 1
            a["p_fc_kw"] = fc_use

        if dg_use > 0:
            a["u_dg"] = 1
            a["p_dg_kw"] = dg_use

        # -----------------------------
        # HARD RELIABILITY REPAIR
        # -----------------------------

        curtail, unserved = _evaluate_balance(prm, a, pv0, load0)

        # override hydrogen reserve if needed
        if unserved > 1e-6:

            fc_extra = _fuelcell_cap_no_reserve_kw(state, prm) - a["p_fc_kw"]

            if fc_extra > 0:

                add = min(unserved, fc_extra)

                a["u_fc"] = 1
                a["p_fc_kw"] += add

                if 0 < a["p_fc_kw"] < prm.fuelcell.p_kw_min:
                    a["p_fc_kw"] = prm.fuelcell.p_kw_min

                curtail, unserved = _evaluate_balance(prm, a, pv0, load0)

        # battery override
        if unserved > 1e-6:

            batt_extra = _battery_discharge_cap_kw(
                state,
                prm,
                prm.battery.soc_min,
            ) - a["p_bat_dis_kw"]

            if batt_extra > 0:

                add = min(unserved, batt_extra)

                a["p_bat_dis_kw"] += add

                curtail, unserved = _evaluate_balance(prm, a, pv0, load0)

        # final diesel correction
        if unserved > 1e-6:

            a["u_dg"] = 1
            a["p_dg_kw"] = min(
                prm.diesel.p_kw_max,
                max(
                    prm.diesel.p_kw_min,
                    a["p_dg_kw"] + unserved + cfg.diesel_early_margin_kw,
                ),
            )

    # --------------------------------------------------
    # SURPLUS CASE
    # --------------------------------------------------

    elif surplus > 0:

        target_soc = max(cfg.target_soc_high, reserve_soc)
        target_h2 = max(cfg.target_h2_high_kg, reserve_h2)

        batt_cap = _battery_charge_cap_kw(state, prm, target_soc)

        charge = min(surplus, batt_cap)

        a["p_bat_ch_kw"] = charge
        surplus -= charge

        el_cap = _electrolyzer_cap_kw(state, prm)

        if (
            state.h2.m_kg < target_h2
            and surplus >= max(cfg.electrolyzer_surplus_threshold_kw,
                               prm.electrolyzer.p_kw_min)
        ):

            el = min(surplus, el_cap)

            if el >= prm.electrolyzer.p_kw_min:
                a["u_el"] = 1
                a["p_el_kw"] = el

    a = _normalize_action(a, prm)

    return a, {
        "reserve_soc": reserve_soc,
        "reserve_h2": reserve_h2,
        **features,
    }

def _action_cost(
    state: MicrogridState,
    prm: MicrogridParams,
    cfg: RiskMPCConfig,
    action: Dict[str, Any],
    pv0: float,
    load0: float,
) -> float:
    curtail, unserved = _evaluate_balance(prm, action, pv0, load0)

    p_dg = float(action["p_dg_kw"])
    fuel = _diesel_fuel_l(prm, p_dg, int(action["u_dg"]))
    next_soc = _predict_next_soc(
        state,
        prm,
        float(action["p_bat_ch_kw"]),
        float(action["p_bat_dis_kw"]),
    )
    next_h2 = _predict_next_h2(
        state,
        prm,
        float(action["p_el_kw"]),
        float(action["p_fc_kw"]),
    )

    batt_use = float(action["p_bat_ch_kw"] + action["p_bat_dis_kw"]) * prm.dt_h
    soc_pen = 45.0 * max(0.0, cfg.target_soc_low - next_soc)
    h2_pen = 35.0 * max(0.0, cfg.target_h2_low_kg - next_h2)
    batt_pen = 0.14 * batt_use

    return (
        cfg.w_diesel * fuel
        + cfg.w_curt * curtail
        + cfg.w_unmet * unserved
        + cfg.hard_unserved_penalty * unserved
        + soc_pen
        + h2_pen
        + batt_pen
    )


def _stage2_economic_refinement(
    state: MicrogridState,
    prm: MicrogridParams,
    cfg: RiskMPCConfig,
    floor_action: Dict[str, Any],
    meta: Dict[str, float],
) -> Dict[str, Any]:
    pv0 = float(meta["pv0"])
    load0 = float(meta["load0"])

    best = _normalize_action(floor_action, prm)
    best_cost = _action_cost(state, prm, cfg, best, pv0, load0)

    candidates: List[Dict[str, Any]] = [dict(best)]

    if best["u_dg"] == 1 and best["p_dg_kw"] > 0.0:
        for frac in (0.05, 0.10, 0.15):
            c = dict(best)
            c["p_dg_kw"] = max(0.0, c["p_dg_kw"] * (1.0 - frac))
            if 0.0 < c["p_dg_kw"] < prm.diesel.p_kw_min:
                c["p_dg_kw"] = 0.0
                c["u_dg"] = 0
            candidates.append(c)

    if best["u_dg"] == 1 and best["p_bat_dis_kw"] > 0.0:
        for frac in (0.15, 0.30, 0.50):
            c = dict(best)
            c["p_bat_dis_kw"] = max(0.0, c["p_bat_dis_kw"] * (1.0 - frac))
            candidates.append(c)

    if best["u_dg"] == 1 and best["u_fc"] == 1 and best["p_fc_kw"] > 0.0:
        for frac in (0.10, 0.20):
            c = dict(best)
            c["p_fc_kw"] = max(0.0, c["p_fc_kw"] * (1.0 - frac))
            if 0.0 < c["p_fc_kw"] < prm.fuelcell.p_kw_min:
                c["p_fc_kw"] = 0.0
                c["u_fc"] = 0
            candidates.append(c)

    for cand in candidates:
        cand = _normalize_action(cand, prm)
        curtail, unserved = _evaluate_balance(prm, cand, pv0, load0)
        if unserved > 1e-8:
            continue
        cost = _action_cost(state, prm, cfg, cand, pv0, load0)
        if cost < best_cost:
            best = cand
            best_cost = cost

    return _normalize_action(best, prm)


def solve_first_action(
    state: MicrogridState,
    pv_hat_kw: np.ndarray,
    load_hat_kw: np.ndarray,
    prm: MicrogridParams,
    cfg: RiskMPCConfig,
) -> Dict[str, Any]:
    pv_hat_kw = np.asarray(pv_hat_kw, dtype=float)
    load_hat_kw = np.asarray(load_hat_kw, dtype=float)

    if len(pv_hat_kw) == 0 or len(load_hat_kw) == 0:
        return _blank_action()

    floor_action, meta = _stage1_reliability_repair(
        state=state,
        prm=prm,
        cfg=cfg,
        pv_hat=pv_hat_kw,
        load_hat=load_hat_kw,
    )

    final_action = _stage2_economic_refinement(
        state=state,
        prm=prm,
        cfg=cfg,
        floor_action=floor_action,
        meta=meta,
    )
    return final_action