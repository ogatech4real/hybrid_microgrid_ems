from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

from ..sim.microgrid_simulator import MicrogridParams, MicrogridState


@dataclass
class MPCConfig:
    horizon_steps: int
    w_diesel: float
    w_curt: float
    w_unserved: float

    # Two-stage control knobs
    reserve_soc_base: float = 0.30
    reserve_soc_max: float = 0.55
    h2_reserve_base_kg: float = 3.0
    h2_reserve_max_kg: float = 15.0
    diesel_early_margin_kw: float = 8.0
    diesel_min_loading_kw: float = 20.0
    battery_support_window_steps: int = 4
    fc_support_window_steps: int = 12
    electrolyzer_surplus_threshold_kw: float = 12.0
    target_soc_high: float = 0.55
    target_soc_low: float = 0.35
    target_h2_high_kg: float = 15.0
    target_h2_low_kg: float = 5.0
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


def _safe_mean(x: np.ndarray) -> float:
    return float(np.mean(x)) if len(x) > 0 else 0.0


def _rolling_deficit(pv_hat: np.ndarray, load_hat: np.ndarray) -> np.ndarray:
    return np.maximum(load_hat - pv_hat, 0.0)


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

    # No simultaneous hydrogen production and use.
    if a["u_el"] == 1 and a["u_fc"] == 1:
        if a["p_el_kw"] >= a["p_fc_kw"]:
            a["u_fc"] = 0
            a["p_fc_kw"] = 0.0
        else:
            a["u_el"] = 0
            a["p_el_kw"] = 0.0

    return a


def _forecast_features(
    pv_hat: np.ndarray,
    load_hat: np.ndarray,
    cfg: MPCConfig,
    prm: MicrogridParams,
) -> Dict[str, float]:
    H = int(min(cfg.horizon_steps, len(pv_hat), len(load_hat)))
    pv_hat = np.asarray(pv_hat[:H], dtype=float)
    load_hat = np.asarray(load_hat[:H], dtype=float)

    deficit = _rolling_deficit(pv_hat, load_hat)
    dt_h = float(prm.dt_h)

    short_steps = max(1, min(cfg.battery_support_window_steps, H))
    med_steps = max(1, min(cfg.fc_support_window_steps, H))

    short_deficit_kwh = float(np.sum(deficit[:short_steps]) * dt_h)
    med_deficit_kwh = float(np.sum(deficit[:med_steps]) * dt_h)
    peak_deficit_kw = float(np.max(deficit)) if H > 0 else 0.0
    mean_deficit_kw = _safe_mean(deficit)
    total_deficit_kwh = float(np.sum(deficit) * dt_h)

    return {
        "short_deficit_kwh": short_deficit_kwh,
        "med_deficit_kwh": med_deficit_kwh,
        "peak_deficit_kw": peak_deficit_kw,
        "mean_deficit_kw": mean_deficit_kw,
        "total_deficit_kwh": total_deficit_kwh,
        "pv0": float(pv_hat[0]) if H > 0 else 0.0,
        "load0": float(load_hat[0]) if H > 0 else 0.0,
    }


def _dynamic_reserves(
    state: MicrogridState,
    prm: MicrogridParams,
    cfg: MPCConfig,
    features: Dict[str, float],
) -> tuple[float, float]:
    batt_ref_kwh = 0.25 * prm.battery.e_kwh
    soc_add = 0.0
    if batt_ref_kwh > 0.0:
        soc_add = 0.18 * min(1.0, features["short_deficit_kwh"] / batt_ref_kwh)

    reserve_soc = _clip(
        cfg.reserve_soc_base + soc_add,
        prm.battery.soc_min,
        min(cfg.reserve_soc_max, prm.battery.soc_max),
    )

    h2_add = 0.0
    h2_ref_kwh = max(1.0, 8.0 * prm.fuelcell.p_kw_max * prm.dt_h)
    if h2_ref_kwh > 0.0:
        h2_add = (cfg.h2_reserve_max_kg - cfg.h2_reserve_base_kg) * min(
            1.0, features["med_deficit_kwh"] / h2_ref_kwh
        )

    reserve_h2 = _clip(
        cfg.h2_reserve_base_kg + h2_add,
        0.0,
        min(cfg.h2_reserve_max_kg, prm.hydrogen.tank_kg),
    )

    # If battery is already low, preserve it more.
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
    cfg: MPCConfig,
    features: Dict[str, float],
    reserve_soc: float,
    reserve_h2: float,
    current_deficit_kw: float,
) -> bool:
    batt_soft = _battery_discharge_cap_kw(state, prm, reserve_soc)
    fc_soft = _fuelcell_cap_kw(state, prm, reserve_h2)

    support_soft = batt_soft + fc_soft
    expected_need = max(current_deficit_kw, features["peak_deficit_kw"], features["mean_deficit_kw"])

    if current_deficit_kw > support_soft + cfg.diesel_early_margin_kw:
        return True
    if expected_need > support_soft + cfg.diesel_early_margin_kw:
        return True
    if state.battery.soc <= cfg.target_soc_low and current_deficit_kw > 0.0:
        return True
    if state.h2.m_kg <= reserve_h2 and current_deficit_kw > batt_soft:
        return True
    return False


def _stage1_reliability_repair(
    state: MicrogridState,
    prm: MicrogridParams,
    cfg: MPCConfig,
    pv_hat: np.ndarray,
    load_hat: np.ndarray,
) -> tuple[Dict[str, Any], Dict[str, float]]:
    features = _forecast_features(pv_hat, load_hat, cfg, prm)
    pv0 = features["pv0"]
    load0 = features["load0"]
    current_deficit = max(load0 - pv0, 0.0)
    current_surplus = max(pv0 - load0, 0.0)

    reserve_soc, reserve_h2 = _dynamic_reserves(state, prm, cfg, features)

    a = _blank_action()

    # Reliability-first deficit coverage.
    if current_deficit > 0.0:
        batt_soft = _battery_discharge_cap_kw(state, prm, reserve_soc)
        fc_soft = _fuelcell_cap_kw(state, prm, reserve_h2)

        # Minimal battery abuse: battery supports transient deficit, not long deficit.
        batt_preferred = min(
            batt_soft,
            current_deficit,
            max(0.0, 0.60 * prm.battery.p_kw),
        )

        remaining = current_deficit - batt_preferred
        fc_preferred = min(fc_soft, remaining)
        remaining -= fc_preferred

        dg_preferred = 0.0
        if remaining > 0.0 or _diesel_should_start_early(
            state,
            prm,
            cfg,
            features,
            reserve_soc,
            reserve_h2,
            current_deficit,
        ):
            base_need = max(
                remaining,
                current_deficit - batt_preferred - fc_preferred,
            )
            dg_preferred = max(
                cfg.diesel_min_loading_kw,
                base_need + cfg.diesel_early_margin_kw,
            )
            dg_preferred = min(prm.diesel.p_kw_max, dg_preferred)

        # Reallocate after diesel start to reduce battery abuse.
        if dg_preferred > 0.0:
            served_by_nonbattery = pv0 + fc_preferred + dg_preferred
            need_after_nonbattery = max(load0 - served_by_nonbattery, 0.0)
            batt_final = min(batt_preferred, need_after_nonbattery)
        else:
            batt_final = batt_preferred

        fc_final = fc_preferred

        a["p_bat_dis_kw"] = max(0.0, batt_final)
        a["u_fc"] = 1 if fc_final > 0.0 else 0
        a["p_fc_kw"] = fc_final if fc_final > 0.0 else 0.0
        a["u_dg"] = 1 if dg_preferred > 0.0 else 0
        a["p_dg_kw"] = dg_preferred if dg_preferred > 0.0 else 0.0

        # Hard reliability release: if still unmet, reserve can be broken.
        curtail, unserved = _evaluate_balance(prm, a, pv0, load0)
        if unserved > 1e-8:
            extra_fc = max(0.0, _fuelcell_cap_no_reserve_kw(state, prm) - a["p_fc_kw"])
            if extra_fc > 0.0:
                inc = min(unserved, extra_fc)
                a["u_fc"] = 1
                a["p_fc_kw"] += inc
                if 0.0 < a["p_fc_kw"] < prm.fuelcell.p_kw_min:
                    a["p_fc_kw"] = prm.fuelcell.p_kw_min
                curtail, unserved = _evaluate_balance(prm, a, pv0, load0)

        if unserved > 1e-8:
            extra_batt = max(0.0, _battery_discharge_cap_kw(state, prm, prm.battery.soc_min) - a["p_bat_dis_kw"])
            if extra_batt > 0.0:
                a["p_bat_dis_kw"] += min(unserved, extra_batt)
                curtail, unserved = _evaluate_balance(prm, a, pv0, load0)

        if unserved > 1e-8:
            desired = a["p_dg_kw"] + unserved + cfg.diesel_early_margin_kw
            a["u_dg"] = 1
            a["p_dg_kw"] = min(prm.diesel.p_kw_max, max(prm.diesel.p_kw_min, desired))

    # Surplus-side reliability-aware storage refill.
    elif current_surplus > 0.0:
        target_soc = max(cfg.target_soc_high, reserve_soc)
        target_h2 = max(cfg.target_h2_high_kg, reserve_h2)

        # Prefer battery first only until moderate healthy SOC.
        p_bch_cap = _battery_charge_cap_kw(state, prm, target_soc)
        p_bch = min(current_surplus, p_bch_cap)
        a["p_bat_ch_kw"] = max(0.0, p_bch)

        residual_surplus = current_surplus - a["p_bat_ch_kw"]

        # Use electrolyzer on true surplus, not by creating cycling.
        el_cap = _electrolyzer_cap_kw(state, prm)
        if residual_surplus >= max(cfg.electrolyzer_surplus_threshold_kw, prm.electrolyzer.p_kw_min):
            p_el = min(residual_surplus, el_cap)
            if p_el >= prm.electrolyzer.p_kw_min:
                a["u_el"] = 1
                a["p_el_kw"] = p_el

        # Final cleanup if aux pushes demand too high.
        a = _normalize_action(a, prm)
        for _ in range(4):
            curtail, unserved = _evaluate_balance(prm, a, pv0, load0)
            if unserved <= 1e-8:
                break
            if a["u_el"] == 1 and a["p_el_kw"] > 0.0:
                a["u_el"] = 0
                a["p_el_kw"] = 0.0
                continue
            if a["p_bat_ch_kw"] > 0.0:
                a["p_bat_ch_kw"] = max(0.0, a["p_bat_ch_kw"] - unserved)
                continue

    a = _normalize_action(a, prm)
    return a, {
        "reserve_soc": reserve_soc,
        "reserve_h2": reserve_h2,
        "pv0": pv0,
        "load0": load0,
        **features,
    }


def _action_cost(
    state: MicrogridState,
    prm: MicrogridParams,
    cfg: MPCConfig,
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
    h2_switch_pen = 0.0
    if int(action["u_el"]) == 1 and int(action["u_fc"]) == 1:
        h2_switch_pen += 1000.0

    # Minimal battery abuse and avoid excessive reserve depletion.
    soc_pen = 40.0 * max(0.0, cfg.target_soc_low - next_soc)
    h2_pen = 30.0 * max(0.0, cfg.target_h2_low_kg - next_h2)
    batt_pen = 0.12 * batt_use

    return (
        cfg.w_diesel * fuel
        + cfg.w_curt * curtail
        + cfg.w_unserved * unserved
        + cfg.hard_unserved_penalty * unserved
        + soc_pen
        + h2_pen
        + batt_pen
        + h2_switch_pen
    )


def _stage2_economic_refinement(
    state: MicrogridState,
    prm: MicrogridParams,
    cfg: MPCConfig,
    floor_action: Dict[str, Any],
    meta: Dict[str, float],
) -> Dict[str, Any]:
    pv0 = float(meta["pv0"])
    load0 = float(meta["load0"])

    best = _normalize_action(floor_action, prm)
    best_cost = _action_cost(state, prm, cfg, best, pv0, load0)

    candidates: List[Dict[str, Any]] = [dict(best)]

    # Safe diesel trimming candidates.
    if best["u_dg"] == 1 and best["p_dg_kw"] > 0.0:
        for frac in (0.05, 0.10, 0.15, 0.20):
            c = dict(best)
            c["p_dg_kw"] = max(
                0.0,
                c["p_dg_kw"] * (1.0 - frac),
            )
            if 0.0 < c["p_dg_kw"] < prm.diesel.p_kw_min:
                c["p_dg_kw"] = 0.0
                c["u_dg"] = 0
            candidates.append(c)

    # If battery is doing too much while diesel is on, reduce cycling slightly.
    if best["u_dg"] == 1 and best["p_bat_dis_kw"] > 0.0:
        for frac in (0.15, 0.30, 0.50):
            c = dict(best)
            c["p_bat_dis_kw"] = max(0.0, c["p_bat_dis_kw"] * (1.0 - frac))
            candidates.append(c)

    # If fuel cell and diesel are both active, try slightly less fuel cell to protect H2.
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

        # Economic stage is not allowed to break feasibility.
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
    cfg: MPCConfig,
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