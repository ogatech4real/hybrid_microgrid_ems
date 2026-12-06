"""Targeted Stage 4 validation using the existing four-cell dispatch path."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np

from src.experiments import gate4f_forecast_consistency as gate4f
from src.experiments import model_mismatch_pilot as pilot
from src.experiments import model_mismatch_validation as validation
from src.experiments.gate3_closure_phase_j import assessed_success
from src.experiments.gate3c_comparison import reliability_metrics

WITNESS_BANDS = {"soc": (.5, .5), "h2_kg": (2.15, 2.17)}
MEASURED_BANDS = {"soc": (.495, .505), "h2_kg": (3.245, 3.255)}
INVENTORY_SLACK = 1e-9
HOURS = 24


def initial_case(*, diesel_available):
    params, state = gate4f.build_case("P4")
    state.h2.m_kg = 3.25
    state.dg.down_count = params.diesel.min_down_steps if diesel_available else 0
    return params, state


def terminal_met(ledger, bands):
    return all(lo - INVENTORY_SLACK <= ledger[key] <= hi + INVENTORY_SLACK
               for key, (lo, hi) in bands.items())


def witness_checks(attempt):
    ledger = attempt["cells"]["PA"]["ledger"]
    opt = attempt["optimizer_params"]
    expected_use = ledger["p_fc_kw"] * opt["dt_h"] / (
        opt["fuelcell"]["eta"] * opt["hydrogen"]["lhv_kwh_per_kg"]
    )
    consumption = ledger["h2_consumed_kg"]
    loss = attempt["prior"]["h2"]["m_kg"] - ledger["h2_kg"]
    result = {
        "witness_fc_power": validation.threshold_check(abs(ledger["p_fc_kw"] - 20.), 2e-5),
        "witness_fc_on": {"value": ledger["u_fc"], "passed": ledger["u_fc"] == 1},
        "witness_positive_h2_use": {"value": consumption, "passed": consumption > 0.},
        "witness_h2_oracle": validation.threshold_check(abs(consumption - expected_use), 1e-9),
        "witness_h2_inventory": validation.threshold_check(abs(consumption - loss), 1e-9),
        "witness_unserved_kwh": validation.threshold_check(ledger["p_unserved_kw"] * opt["dt_h"], 2e-5),
        "witness_terminal": {"passed": terminal_met(ledger, WITNESS_BANDS)},
        "witness_optimal_stages": {"passed": len(attempt["solver"]["stages"]) >= 2 and
                                   all(s["status_code"] == 0 for s in attempt["solver"]["stages"])},
    }
    for field in ("h2_produced_kg", "p_el_kw", "p_dg_kw", "p_bat_ch_kw", "p_bat_dis_kw"):
        result[f"witness_zero_{field}"] = validation.threshold_check(abs(ledger[field]), 1e-6)
    return result


def run_witnesses(out):
    rows = []
    for policy in gate4f.POLICIES:
        params, state = initial_case(diesel_available=False)
        accepted, attempt = validation.run_transition(
            case_id=f"witness_{policy}", policy=policy, step_index=0, remaining=1, state=state,
            optimizer_params=params, plant_params=validation.execution_params(params, {}),
            forecast_loads=[20.], forecast_pvs=[0.], actual_load_kw=20., actual_pv_kw=0.,
            planner=partial(validation.solve_dispatch, terminal_bands=WITNESS_BANDS),
            extra_checks=witness_checks, attempt_path=out / "witness_certified.jsonl",
            rejected_path=out / "witness_rejected.jsonl",
        )
        ledger = attempt["cells"].get("PA", {}).get("ledger")
        rows.append(dict(policy=policy, certified=accepted is not None,
                         completed_hours=int(accepted is not None), reasons=attempt["reason_codes"],
                         terminal_bounds=WITNESS_BANDS, plan=attempt["plan"], actual=ledger,
                         frozen_checks=attempt["frozen_checks"], qualification=attempt["evidence_checks"]))
        print(rows[-1]["policy"], "witness", rows[-1]["certified"], rows[-1]["reasons"], flush=True)
    save_json(out / "witness_summary.json", rows)
    return all(row["certified"] for row in rows)


def summarize_measured(case, attempts, operating, state, dt_h, *, bands=MEASURED_BANDS, offset=HOURS):
    certified = [attempt for attempt in attempts if attempt["certified"]]
    ledgers = [a["cells"]["PA"]["ledger"] for a in certified]
    last = ledgers[-1] if ledgers else {"soc": state.battery.soc, "h2_kg": state.h2.m_kg}
    completed = len(operating) == case["hours"]
    joint_reserve = completed and terminal_met(last, bands)
    reliability = reliability_metrics([row["p_unserved_kw"] for row in ledgers], dt_h) if ledgers else {
        "raw_unserved_kwh": 0., "engineering_unserved_kwh": 0., "engineering_loss_event_count": 0,
    }
    result = pilot.summarize(case, offset, attempts, operating)
    result.update(
        status="COMPLETE" if joint_reserve else "COMPLETE_TARGET_MISSED" if completed else "STOPPED_UNCERTIFIED",
        completed_steps=len(operating), hours=case["hours"], joint_reserve_met=joint_reserve,
        el_clipping_kwh=sum(max(0., a["issued_action"].get("p_el_kw", 0.) -
                               a["cells"]["PA"]["ledger"]["p_el_kw"]) * dt_h for a in certified),
        reliability=reliability,
        diesel_fuel_l=sum(row["diesel_fuel_l"] for row in ledgers),
        flows_kwh={key: sum(row[key] * dt_h for row in ledgers) for key in
                   ("load_kw", "pv_kw", "p_dg_kw", "p_bat_ch_kw", "p_bat_dis_kw", "p_el_kw", "p_comp_kw", "p_fc_kw",
                    "p_pv_curt_kw", "p_dump_kw")},
        h2_produced_kg=sum(row["h2_produced_kg"] for row in ledgers),
        h2_consumed_kg=sum(row["h2_consumed_kg"] for row in ledgers),
        initial={"soc": state.battery.soc, "h2_kg": state.h2.m_kg},
        final={"soc": last["soc"], "h2_kg": last["h2_kg"]},
        final_planned=attempts[-1]["plan"] if completed else None,
        electrical_max_abs_kw_by_cell={name: max((
            abs(a["cells"][name]["ledger"]["p_balance_error_kw"]) for a in certified), default=None)
            for name in ("MR", "MA", "PR", "PA")},
    )
    # Gate 4F historically passes the raw integrated shortfall under this key.
    result["engineering_unserved_kwh"] = reliability["raw_unserved_kwh"]
    result["strict_pass"] = assessed_success(result)
    return result


def run_measured(out):
    witnesses = json.loads((out / "witness_summary.json").read_text(encoding="utf-8"))
    if not all(row["certified"] for row in witnesses):
        raise RuntimeError("Measured dispatch requires all three witnesses to pass")
    evidence = json.loads((out / "norwegian_demand.json").read_text(encoding="utf-8"))
    load = np.asarray([row["load_kw"] for row in evidence["hours"]])
    if len(load) != 2 * HOURS or not np.isfinite(load).all() or (load < 0).any():
        raise ValueError("Expected one day of history and one measured dispatch day")
    pv = np.zeros_like(load)
    results = []
    transition = partial(validation.run_transition,
                         planner=partial(validation.solve_dispatch, terminal_bands=MEASURED_BANDS))
    for policy in gate4f.POLICIES:
        params, state = initial_case(diesel_available=True)
        case = dict(id=f"january_2_{policy}", policy=policy, load_scale=1., hours=HOURS, overrides={})
        attempts, operating = pilot.run_case(
            case, state=state, optimizer_params=params, plant_params=validation.execution_params(params, {}),
            reference_load=load, reference_pv=pv, offset=HOURS, window=HOURS, horizon=gate4f.HORIZON,
            margin=0., time_limit=12., out=out, transition=transition,
        )
        result = summarize_measured(case, attempts, operating, state, params.dt_h)
        results.append(result)
        print(policy, "measured", result["completed_steps"], "strict", result["strict_pass"],
              result["failure_reasons"], flush=True)
    pairwise = [
        {"left": a["policy"], "right": b["policy"],
         "terminal_soc_difference": abs(a["final"]["soc"] - b["final"]["soc"]),
         "terminal_h2_difference_kg": abs(a["final"]["h2_kg"] - b["final"]["h2_kg"]),
         "fuel_difference_right_minus_left_l": b["diesel_fuel_l"] - a["diesel_fuel_l"]}
        for a, b in combinations(results, 2)
    ]
    admissible = all(row["strict_pass"] for row in results) and all(
        row["terminal_soc_difference"] <= .005 and row["terminal_h2_difference_kg"] <= .010
        for row in pairwise
    )
    save_json(out / "measured_summary.json", {"bands": MEASURED_BANDS, "cases": results,
              "paired_fuel_qualified": admissible, "pairwise": pairwise if admissible else None})


def save_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("witness", "measured"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    artifacts = ("witness_certified.jsonl", "witness_rejected.jsonl", "witness_summary.json") if (
        args.phase == "witness"
    ) else ("certified_attempts.jsonl", "rejected_attempts.jsonl", "certified_operating.jsonl", "measured_summary.json")
    if any((args.out / name).exists() for name in artifacts):
        raise FileExistsError("Phase outputs already exist")
    if args.phase == "witness":
        return 0 if run_witnesses(args.out) else 1
    run_measured(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
