"""Run the predeclared Stage 5 cases through the existing opt-in loop."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import subprocess
import sys
from functools import partial
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from src.experiments import model_mismatch_pilot as pilot
from src.experiments import model_mismatch_validation as validation
from src.experiments import stage4_validation as stage4
from src.experiments.gate3b_predictive import causal_forecast

OFF = 24
TANK_EPS = 1e-6
COMPARISON_METRICS = ("diesel_fuel_l", "battery_throughput_kwh", "h2_produced_kg",
                      "h2_consumed_kg", "raw_unserved_kwh", "engineering_unserved_kwh_physical",
                      "engineering_loss_events")


class SolverBudget:
    def __init__(self, seconds):
        self.limit = seconds
        self.elapsed = 0.
        self.stages = 0

    def __call__(self, solve, model, objective, limit):
        remaining = self.limit - self.elapsed
        if remaining <= 0:
            raise RuntimeError("Campaign solver wall-time budget exhausted")
        start = perf_counter()
        try:
            self.stages += 1
            return solve(model, objective, min(limit, remaining))
        finally:
            self.elapsed += perf_counter() - start


def issue_forecast(load, pv, index, horizon, margin, *, mode):
    if margin != 0 or index < OFF or horizon > 12:
        raise ValueError("Invalid Stage 5 forecast timing")
    if mode == "declared_fixture":
        return load[index:index + horizon], pv[index:index + horizon]
    # A lag-24 planner receives a dummy current element and no future loads.
    current = float(load[index - OFF if mode == "lag24" else index])
    past = np.append(load[:index], np.nan)
    past_pv = np.append(pv[:index], np.nan)
    return (causal_forecast(past, index, horizon, nowcast=current),
            causal_forecast(past_pv, index, horizon, nowcast=0.))


def source_indices(index, horizon, mode):
    if mode == "declared_fixture":
        return list(range(index, index + horizon))
    first = index - OFF if mode == "lag24" else index
    return [first, *range(index + 1 - OFF, index + horizon - OFF)]


def check_attempt(attempt, load, pv, mode):
    index = attempt["step_index"]
    forecast = attempt["forecast"]
    keys = source_indices(index, len(forecast["load_kw"]), mode)
    if list(forecast["load_kw"]) != [float(load[i]) for i in keys] or (
        list(forecast["pv_kw"]) != [float(pv[i]) for i in keys]
    ):
        raise RuntimeError("Forecast values do not match the declared source timestamps")
    if mode == "lag24" and any(key >= index for key in keys):
        raise RuntimeError("Noncausal lag-24 forecast")
    if attempt["actual"] != {"load_kw": float(load[index]), "pv_kw": float(pv[index])}:
        raise RuntimeError("Realised plant inputs differ from the case schedule")
    error = attempt["error"]
    if error and (error["phase"] == "validation" or error["type"] in {"KeyError", "TypeError"}):
        raise RuntimeError(f"Implementation failure: {error}")
    stage1 = None
    for stage in attempt["solver"]["stages"]:
        if stage["stage"] == "reliability":
            stage1 = stage
        elif stage1 is None or stage1["status_code"] != 0 or abs(
                stage["shed_cap_kwh"] - stage1["shed_total_kwh"]) > 1e-9:
            raise RuntimeError("Stage 2 cap differs from the certified Stage 1 shed optimum")
    for cell in attempt["cells"].values():
        ledger = cell["ledger"]
        if ledger is None or cell["error"]:
            continue
        inventory = attempt["prior"]["h2"]["m_kg"] + ledger["h2_produced_kg"] - ledger["h2_consumed_kg"]
        if abs(inventory - ledger["h2_kg"]) > 1e-9:
            raise RuntimeError("Executed H2 ledger fails mass balance")
    return keys


def compact(attempt, mode):
    return {
        "case_id": attempt["case_id"], "step_index": attempt["step_index"],
        "certified": True, "forecast": attempt["forecast"], "actual": attempt["actual"],
        "forecast_source_indices": source_indices(attempt["step_index"], len(attempt["forecast"]["load_kw"]), mode),
        "prior": attempt["prior"], "issued_action": attempt["issued_action"],
        "plan": attempt["plan"], "actual_ledger": attempt["cells"]["PA"]["ledger"],
        "realised_next_state": attempt["cells"]["PA"]["next_state"],
        "history_before": attempt["history_before"], "reserve_decision": attempt.get("reserve_decision"),
        "optimizer_constraints": attempt["optimizer_constraints"],
        "balance_kw": {name: cell["ledger"]["p_balance_error_kw"] for name, cell in attempt["cells"].items()},
        "state_residuals": attempt["diagnostics"]["state_effects"],
        "stages": [{key: stage[key] for key in ("stage", "status_code", "shed_total_kwh", "shed_cap_kwh")}
                   for stage in attempt["solver"]["stages"]],
    }


def stage5_planner(*args, remaining, manifest, bands, budget, **kwargs):
    if 1 < remaining <= 12:
        lo, hi = bands["h2_kg"]
        bands = dict(bands, h2_kg=(lo + manifest["terminal_approach_guard_kg"], hi))
    return validation.solve_dispatch(
        *args, remaining=remaining, terminal_bands=bands, stage_runner=budget,
        reliability_tolerance_kwh=manifest["stage2_allowance_kwh"], **kwargs,
    )


def case_inputs(manifest, arm, measured):
    params, state = stage4.initial_case(diesel_available=True)
    state.h2.m_kg = manifest["initial_h2_kg"]
    params.battery.e_kwh = arm["battery_kwh"]
    params.hydrogen.tank_kg = arm["tank_kg"]
    daily = manifest["daily"]
    load = np.array([row["load_kw"] for row in measured], dtype=float)
    pv = np.full_like(load, daily["pv_kw"])
    if arm["forecast"] == "declared_fixture":
        fixture = manifest["tank_fixture"]
        state.battery.soc = fixture["initial_and_terminal_soc"]
        soc_band = (state.battery.soc, state.battery.soc)
        state.dg.down_count = fixture["diesel_down_count"]
        pv[OFF] = load[OFF] + fixture["first_hour_pv_surplus_kw"]
        pv[OFF + 1] = fixture["second_hour_pv_kw"]
        load[OFF + 1] += fixture["second_hour_synthetic_demand_kw"]
    else:
        state.battery.soc = params.battery.soc_min + daily["initial_usable_battery_kwh"] / params.battery.e_kwh
        soc_band = tuple(params.battery.soc_min + value / params.battery.e_kwh
                         for value in daily["terminal_usable_battery_kwh"])
    return params, state, load, pv, {"soc": soc_band, "h2_kg": manifest["terminal_h2_kg"]}


def forecast_statistics(attempts):
    targets = {a["step_index"]: a["actual"]["load_kw"] - a["actual"]["pv_kw"]
               for a in attempts if a["certified"]}
    errors = {}
    for attempt in attempts:
        if not attempt["certified"]:
            continue
        f = attempt["forecast"]
        for lead, (load, pv) in enumerate(zip(f["load_kw"], f["pv_kw"])):
            target = attempt["step_index"] + lead
            if target in targets:
                errors.setdefault(lead, []).append(targets[target] - (load - pv))
    return {lead: {"n": len(values), "mae_kw": float(np.mean(np.abs(values))),
                   "bias_kw_actual_minus_forecast": float(np.mean(values)),
                   "rmse_kw": float(np.sqrt(np.mean(np.square(values))))}
            for lead, values in errors.items()}


def run_case(manifest, date, arm_name, policy, measured, budget, out):
    arm = manifest["arms"][arm_name]
    mode = arm["forecast"]
    params, state, load, pv, bands = case_inputs(manifest, arm, measured)
    case = dict(id=f"{date}_{arm_name}_{policy}", policy=policy, hours=arm["hours"],
                load_scale=1., overrides={})
    planner = partial(stage5_planner, manifest=manifest, bands=bands, budget=budget)
    start = budget.elapsed
    attempts, operating = pilot.run_case(
        case, state=state, optimizer_params=params, plant_params=params,
        reference_load=load, reference_pv=pv, offset=OFF, window=case["hours"], horizon=manifest["daily"]["horizon"],
        margin=0., time_limit=manifest["solver_time_limit_s"], out=out,
        transition=partial(validation.run_transition, planner=planner,
                           compact_certified=partial(compact, mode=mode)),
        forecast_inputs=partial(issue_forecast, mode=mode), write_operating=False,
    )
    for i, a in enumerate(attempts):
        check_attempt(a, load, pv, mode)
        if i and a["prior"] != attempts[i - 1]["cells"]["PA"]["next_state"]:
            raise RuntimeError("Closed loop did not advance the realised state")
        if a["history_before"]["count"] != i:
            raise RuntimeError("Causal history advanced without a certified transition")
    row = stage4.summarize_measured(case, attempts, operating, state, params.dt_h, bands=bands, offset=OFF)
    cap = params.hydrogen.tank_kg
    ledgers = [a["cells"]["PA"]["ledger"] for a in attempts if a["certified"]]
    results = {
        "date": date, "arm": arm_name, "forecast_mode": mode, "terminal_bands": bands,
        "battery_kwh": params.battery.e_kwh, "tank_kg": cap, "forecast_errors": forecast_statistics(attempts),
        "initial_usable_battery_kwh": (state.battery.soc - params.battery.soc_min) * params.battery.e_kwh,
        "final_usable_battery_kwh": (row["final"]["soc"] - params.battery.soc_min) * params.battery.e_kwh,
        "battery_throughput_kwh": row["flows_kwh"]["p_bat_ch_kw"] + row["flows_kwh"]["p_bat_dis_kw"],
        "raw_unserved_kwh": row["reliability"]["raw_unserved_kwh"],
        "engineering_unserved_kwh_physical": row["reliability"]["engineering_unserved_kwh"],
        "engineering_loss_events": row["reliability"]["engineering_loss_event_count"],
        "solver_wall_s": budget.elapsed - start,
        "stage2_above_stage1_by_1e_7_count": sum(
            st["shed_total_kwh"] is not None and st["shed_total_kwh"] - st["shed_cap_kwh"] > 1e-7
            for a in attempts for st in a["solver"]["stages"] if st["stage"] == "fuel"),
        "near_tank_upper_hours": sum(abs(cap - ledger["h2_kg"]) <= TANK_EPS for ledger in ledgers),
        "near_soc_lower_hours": sum(abs(ledger["soc"] - params.battery.soc_min) <= 1e-6 for ledger in ledgers),
        "near_soc_upper_hours": sum(abs(ledger["soc"] - params.battery.soc_max) <= 1e-6 for ledger in ledgers),
        "near_battery_inverter_hours": sum(max(ledger["p_bat_ch_kw"], ledger["p_bat_dis_kw"])
                                          >= params.battery.p_kw - 1e-6 for ledger in ledgers),
        "inventory_range": {key: [min(values), max(values)] for key, values in {
            "h2_kg": [state.h2.m_kg] + [x["h2_kg"] for x in ledgers],
            "usable_battery_kwh": [(state.battery.soc - params.battery.soc_min) * params.battery.e_kwh] +
                                  [(x["soc"] - params.battery.soc_min) * params.battery.e_kwh for x in ledgers],
        }.items()},
    }
    if mode == "declared_fixture" and len(ledgers) == 2:
        results["tank_witness"] = dict(hour1_production_kg=ledgers[0]["h2_produced_kg"],
                                       hour1_el_kw=ledgers[0]["p_el_kw"],
                                       hour1_planned_kg=attempts[0]["plan"]["planned_h2_kg"],
                                       hour1_executed_kg=ledgers[0]["h2_kg"],
                                       hour2_fc_kw=ledgers[1]["p_fc_kw"],
                                       hour2_h2_consumed_kg=ledgers[1]["h2_consumed_kg"],
                                       min_executed_headroom_kg=cap - max(l["h2_kg"] for l in ledgers))
    row.update(results)
    return row


def tank_activation(low, high):
    small, large = low.get("tank_witness"), high.get("tank_witness")
    return bool(small and large and all(w["hour1_el_kw"] > 0 and w["hour1_production_kg"] > 0 and
                                       w["hour2_fc_kw"] > 0 and w["hour2_h2_consumed_kg"] > 0
                                       for w in (small, large)) and
                abs(small["hour1_executed_kg"] - low["tank_kg"]) <= TANK_EPS and
                abs(small["hour1_planned_kg"] - low["tank_kg"]) <= TANK_EPS and
                large["hour1_executed_kg"] > low["tank_kg"] + TANK_EPS and
                large["min_executed_headroom_kg"] > TANK_EPS)


def matched(a, b, *, battery=False):
    if battery:
        soc_ok = abs(a["final_usable_battery_kwh"] - b["final_usable_battery_kwh"]) <= 1.
    else:
        soc_ok = abs(a["final"]["soc"] - b["final"]["soc"]) <= .005
    return soc_ok and abs(a["final"]["h2_kg"] - b["final"]["h2_kg"]) <= .010


def comparisons(manifest, rows):
    by = {(r["date"], r["arm"], r["policy"]): r for r in rows}
    policies = manifest["policies"]
    table = []

    def comparison(date, contrast, left, right, a, b, reasons):
        table.append(dict(date=date, contrast=contrast, left=left, right=right,
                          eligible=not reasons, reason="; ".join(dict.fromkeys(reasons)),
                          **{f"delta_{key}": b[key] - a[key] if not reasons else None
                             for key in COMPARISON_METRICS}))

    for block in manifest["dates"]:
        date = block["day"]
        trips, by_arm = {}, {}
        for arm in manifest["arms"]:
            group = [by.get((date, arm, p)) for p in policies]
            by_arm[arm] = dict(zip(policies, group))
            reasons = []
            if any(x is None for x in group):
                reasons.append("missing case")
            elif not all(x["strict_pass"] for x in group):
                reasons.append("triplet strict acceptance failed")
            elif not all(matched(a, b) for a, b in combinations(group, 2)):
                reasons.append("within-arm terminal mismatch")
            trips[arm] = reasons
            for a, b in combinations(policies, 2):
                comparison(date, f"policy:{arm}", a, b, by_arm[arm][a], by_arm[arm][b], reasons)
        for key, left, right in (
            ("battery", "daily_reference", "daily_battery"),
            ("forecast", "daily_reference", "daily_forecast"),
            ("tank", "tank_control", "tank_contrast"),
        ):
            for policy in policies:
                a, b = by_arm[left][policy], by_arm[right][policy]
                reasons = [f"{left}: {r}" for r in trips[left]] + [f"{right}: {r}" for r in trips[right]]
                if a and b:
                    if not matched(a, b, battery=key == "battery"):
                        reasons.append("cross-arm terminal mismatch")
                    if key == "tank" and not tank_activation(b, a):
                        reasons.append("tank activation failed")
                comparison(date, f"factor:{key}", f"{policy}:{left}", f"{policy}:{right}", a, b, reasons)
    return table


def descriptive(table):
    groups = {}
    for row in table:
        groups.setdefault((row["contrast"], row["left"], row["right"]), []).append(row)
    results = []
    for (contrast, left, right), rows in groups.items():
        eligible = [r for r in rows if r["eligible"]]
        metrics = None
        if len(eligible) == 3:
            metrics = {}
            for key in COMPARISON_METRICS:
                values = [r[f"delta_{key}"] for r in eligible]
                loo = [statistics.mean(values[:i] + values[i + 1:]) for i in range(3)]
                metrics[key] = dict(block_differences=values, mean=statistics.mean(values),
                                    median=statistics.median(values), range=[min(values), max(values)],
                                    leave_one_block_out_mean_range=[min(loo), max(loo)])
        results.append(dict(contrast=contrast, left=left, right=right, eligible_blocks=len(eligible),
                            scheduled_blocks=len(rows), pooled=metrics))
    return results


def verify():
    output = subprocess.check_output([sys.executable, "scripts/pipeline.py", "verify"], text=True)
    result = json.loads(output)
    if result["status"] != "PASS":
        raise RuntimeError("Frozen verification failed")
    return result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def campaign(out):
    manifest_path, measured_path = out / "manifest.json", out / "measured_inputs.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    measured = json.loads(measured_path.read_text(encoding="utf-8"))
    if measured["source_md5"] != manifest["source_md5"] or measured["meter_ids"] != manifest["meters"]:
        raise RuntimeError("Measured intake differs from the manifest")
    if any((out / name).exists() for name in ("summary.json", "certified_attempts.jsonl", "rejected_attempts.jsonl")):
        raise FileExistsError("Use fresh output files")
    # An empty rejection file explicitly records zero rejected attempts if all transitions certify.
    (out / "rejected_attempts.jsonl").touch(exist_ok=False)
    before = verify()
    provenance = dict(manifest_sha256=sha(manifest_path), measured_inputs_sha256=sha(measured_path),
                      python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      runner_sha256=sha(__file__))
    budget = SolverBudget(manifest["max_solver_wall_s"])
    all_cases = [(d["day"], arm, p) for d in manifest["dates"] for arm in manifest["arms"] for p in manifest["policies"]]
    first = manifest["dates"][0]["day"]
    qualification = ([(first, "daily_reference", p) for p in manifest["policies"]] +
                     [(first, arm, "fixed_2kg") for arm in ("tank_control", "tank_contrast")])
    order = qualification + [c for c in all_cases if c not in qualification]
    if (len(order) != manifest["max_runs"] or len(set(order)) != len(order) or
            sum(manifest["arms"][arm]["hours"] for _, arm, _ in order) != manifest["max_attempted_hours"]):
        raise RuntimeError("Case schedule differs from the approved budget")
    results = []
    hours = 0
    checkpoint = None
    stop = "matrix_complete"
    try:
        for date, arm, policy in order:
            if budget.elapsed >= budget.limit or hours + manifest["arms"][arm]["hours"] > manifest["max_attempted_hours"]:
                stop = "budget"
                break
            result = run_case(manifest, date, arm, policy, measured["blocks"][date], budget, out)
            results.append(result)
            hours += result["attempted_hours"]
            print(date, arm, policy, result["completed_hours"], result["strict_pass"],
                  result["failure_reasons"], flush=True)
            if len(results) == len(qualification):
                checkpoint = dict(verification=verify(), strict=[r["strict_pass"] for r in results],
                                  february_fix_tank_activation=tank_activation(results[4], results[3]))
                if sha(manifest_path) != provenance["manifest_sha256"] or sha(measured_path) != provenance["measured_inputs_sha256"]:
                    raise RuntimeError("Manifest or measured input changed during qualification")
                print("February checkpoint", checkpoint["strict"], checkpoint["february_fix_tank_activation"], flush=True)
    except (RuntimeError, ValueError, TypeError, KeyError, OSError) as exc:
        stop = f"implementation_or_integrity_failure: {exc}"
        raise
    finally:
        after = verify()
        table = comparisons(manifest, results)
        summary = dict(configuration=manifest["configuration"], provenance=provenance,
                       frozen_before=before, frozen_after=after, qualification=checkpoint, stop=stop,
                       runs=len(results), attempted_hours=hours, solver_wall_s=budget.elapsed,
                       solver_stages=budget.stages, cases=results, descriptive=descriptive(table))
        stage4.save_json(out / "summary.json", summary)
        with (out / "comparison_table.csv").open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    campaign(parser.parse_args().out)


if __name__ == "__main__":
    main()
