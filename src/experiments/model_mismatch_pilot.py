"""Small, manifest-driven closed-loop pilot using the four-cell validator."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from dataclasses import asdict
from itertools import takewhile
from pathlib import Path

import numpy as np
import scipy

from src.experiments import model_mismatch_validation as validator
from src.experiments import gate4f_forecast_consistency as gate4f

ARCHIVED_TRACE = Path(
    "evidence/original_24h/gate4f_forecast_consistency/gate4f_dispatch_trace.csv"
)
POWER_COMMANDS = ("p_bat_ch_kw", "p_bat_dis_kw", "p_el_kw", "p_fc_kw", "p_dg_kw")
CLIP_EPS_KW = 1e-6
ARCHIVE_ATOL = 1e-9


def run_case(case, *, state, optimizer_params, plant_params, reference_load, reference_pv,
             offset, window, horizon, margin, time_limit, out, transition=validator.run_transition,
             forecast_inputs=gate4f.planning_inputs, write_operating=True):
    history = validator.CausalReserveHistory()
    attempts = []
    operating_rows = []
    for hour in range(case["hours"]):
        index = offset + hour
        remaining = window - hour
        fl, fp = forecast_inputs(reference_load, reference_pv, index,
                                       min(horizon, remaining), margin)
        actual_load = float(reference_load[index]) * case["load_scale"]
        actual_pv = float(reference_pv[index])
        accepted, attempt = transition(
            case_id=case["id"], step_index=index, policy=case["policy"], remaining=remaining,
            time_limit=time_limit, planning_margin_kw=margin,
            injected_fault=list(case["overrides"]) or None,
            state=state, optimizer_params=optimizer_params, plant_params=plant_params,
            forecast_loads=fl, forecast_pvs=fp, actual_load_kw=actual_load,
            actual_pv_kw=actual_pv, history=history, attempt_path=out / "certified_attempts.jsonl",
            rejected_path=out / "rejected_attempts.jsonl",
        )
        attempts.append(attempt)
        if accepted is None:
            break
        state, ledger = accepted
        reserve = attempt.get("reserve_decision") or {}
        row = dict(
            case_id=case["id"], step_index=index, state=asdict(state),
            soc=state.battery.soc, h2_kg=state.h2.m_kg,
            diesel_fuel_l=ledger["diesel_fuel_l"],
            unserved_kwh=ledger["p_unserved_kw"] * plant_params.dt_h,
            history_count=history.count, reserve_decision=reserve,
            clipping=command_changes(attempt, "PA"),
            state_effects=attempt["diagnostics"]["state_effects"],
        )
        if write_operating:
            validator.write_attempt(out / "certified_operating.jsonl", row)
        operating_rows.append(row)
    return attempts, operating_rows


def command_changes(attempt, cell):
    ledger = attempt["cells"].get(cell, {}).get("ledger")
    action = attempt["issued_action"]
    if ledger is None or action is None:
        return None
    deltas = {key: float(ledger[key] - action.get(key, 0.)) for key in POWER_COMMANDS}
    return {
        "executed_minus_issued_kw": deltas,
        "clipped_kw": {key: -value for key, value in deltas.items() if value < -CLIP_EPS_KW},
        "raised_kw": {key: value for key, value in deltas.items() if value > CLIP_EPS_KW},
        "commitment_changed": [key for key in ("u_el", "u_fc", "u_dg")
                               if int(ledger[key]) != action.get(key, 0)],
    }


def excited(attempt, overrides):
    if not overrides or attempt["diagnostics"] is None:
        return False
    field, value = next(iter(overrides.items()))
    if field == "electrolyzer.p_kw_min":
        action = attempt["issued_action"]
        return bool(action.get("u_el") and value > action["p_el_kw"] + CLIP_EPS_KW)
    channel = {"battery.eta_ch": "p_bat_ch_kw", "battery.eta_dis": "p_bat_dis_kw",
               "electrolyzer.eta": "p_el_kw"}[field]
    return any(attempt["cells"][name]["ledger"][channel] > CLIP_EPS_KW for name in ("MR", "MA"))


def summarize(case, offset, attempts, certified):
    evaluable = [a for a in attempts if a["diagnostics"] is not None]
    active = [a for a in evaluable if excited(a, case["overrides"])]
    detections = [a for a in evaluable if a["diagnostics"]["parameter_response_detected"]]
    active_detections = sum(a["diagnostics"]["parameter_response_detected"] for a in active)
    failures = [a for a in attempts if not a["certified"]]
    result = dict(
        case_id=case["id"], policy=case["policy"], control=case.get("control"),
        attempted_hours=len(attempts), completed_hours=len(certified),
        requested_hours=case["hours"], diagnostically_evaluable_hours=len(evaluable),
        active_fault_hours=len(active), detected_hours=len(detections),
        active_fault_detection_rate=active_detections / len(active) if active else None,
        false_alarm_count=None if case["overrides"] else len(detections),
        false_alarm_rate=None if case["overrides"] or not evaluable else len(detections) / len(evaluable),
        first_detection_step=detections[0]["step_index"] if detections else None,
        detection_delay_hours=detections[0]["step_index"] - offset if detections else None,
        certification_failures=len(failures), stop_step=failures[0]["step_index"] if failures else None,
        failure_reasons=dict(Counter(reason for a in failures for reason in a["reason_codes"])),
        adaptive_checks=sum((a.get("reserve_decision") or {}).get("emergency_checked", False)
                            for a in attempts),
        adaptive_releases=sum((a.get("reserve_decision") or {}).get("emergency_released", False)
                              for a in attempts),
        adaptive_completed_history=certified[-1]["history_count"] if certified else 0,
        actual_clipping_hours_attempted=sum(bool((command_changes(a, "PA") or {}).get("clipped_kw"))
                                            for a in attempts),
        actual_clipping_hours_certified=sum(bool(row["clipping"]["clipped_kw"]) for row in certified),
        final_certified_state=certified[-1]["state"] if certified else None,
        detection_state_effects=detections[0]["diagnostics"]["state_effects"] if detections else None,
    )
    result["residual_envelopes"] = {
        channel: {key: max((abs(a["diagnostics"]["state_effects"][channel][key]) for a in evaluable),
                           default=None)
                  for key in ("matched_plan_residual", "reference_plan_residual", "total_residual",
                              "parameter_effect_reference", "parameter_effect_actual")}
        for channel in ("soc", "h2_kg")
    }
    return result


def compare_archive(case, offset, certified, archive):
    stress = "nominal" if case["load_scale"] == 1 else "load_plus_5pct"
    expected = [row for row in archive if row["stress"] == stress and row["policy"] == case["policy"]
                and int(row["offset"]) == offset and int(row["step_index"]) < offset + case["hours"]]
    keys_match = [row["step_index"] for row in certified] == [int(row["step_index"]) for row in expected]
    differences = {
        key: max((abs(row[key] - float(arch[key])) for row, arch in zip(certified, expected)),
                 default=None)
        for key in ("soc", "h2_kg", "diesel_fuel_l", "unserved_kwh")
    }
    releases_match = all(bool(row["reserve_decision"].get("emergency_released")) ==
                         bool(int(arch["emergency_released"])) for row, arch in zip(certified, expected))
    return dict(stress=stress, expected_hours=len(expected), matched_steps=keys_match,
                max_abs_difference=differences, release_flags_match=releases_match, tolerance=ARCHIVE_ATOL,
                equivalent=keys_match and bool(expected) and releases_match and
                all(value <= ARCHIVE_ATOL for value in differences.values()))


def synthetic_inputs(opt, state, manifest):
    spec = manifest["synthetic"]
    offset, window = spec["start_index"], spec["terminal_window_hours"]
    load = np.full(offset + window, spec["historical_and_future_load_kw"], dtype=float)
    pv = np.full(offset + window, spec["historical_and_future_pv_kw"], dtype=float)
    load[offset] = spec["initial_load_kw"]
    minimum = opt.electrolyzer.p_kw_min
    production = minimum * opt.electrolyzer.eta / opt.hydrogen.lhv_kwh_per_kg
    pv[offset] = (load[offset] + minimum + opt.electrolyzer.aux_beta_kw +
                  production * opt.electrolyzer.aux_alpha_kw_per_kgph +
                  spec["pv_headroom_above_nominal_10_kw_electrolysis_and_aux_kw"])
    floor = gate4f.terminal_constraints(opt, "fixed_2kg", 0., window)["hard_terminal_h2_floor_kg"]
    state.h2.m_kg = floor - production * opt.dt_h
    return load, pv, offset, window


def pilot(manifest_path, out):
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw.decode("utf-8-sig"))
    out.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "certified_attempts.jsonl", "rejected_attempts.jsonl",
                 "certified_operating.jsonl"):
        if (out / name).exists():
            raise FileExistsError(f"Use a fresh pilot output directory: {out / name}")
    cases = manifest["cases"]
    controls = {case["id"]: case for case in cases if not case["overrides"]}
    for case in cases:
        if not case["overrides"]:
            continue
        control = controls[case["control"]]
        if len(case["overrides"]) != 1 or any(
            case[key] != control[key] for key in ("source", "policy", "hours", "load_scale")
        ):
            raise ValueError(f"Invalid matched control for {case['id']}")
    if len(controls) != len(list(takewhile(lambda c: not c["overrides"], cases))):
        raise ValueError("Run all matched controls before interventions")

    _, archive_load, archive_pv = gate4f.load_case(profile="evening_peak")
    with ARCHIVED_TRACE.open(encoding="utf-8", newline="") as file:
        archive = list(csv.DictReader(file))
    summaries = []
    for case in cases:
        opt, state = gate4f.build_case("P4")
        initial_state = state
        if opt.dt_h != manifest["dt_h"]:
            raise ValueError("Manifest timestep differs from original P4")
        if case["source"] == "archive":
            load, pv = archive_load, archive_pv
            offset, window = manifest["archived_offset"], manifest["archived_window_hours"]
            margin = manifest["archived_planning_margin_kw"]
        else:
            load, pv, offset, window = synthetic_inputs(opt, state, manifest)
            margin = manifest["synthetic_planning_margin_kw"]
        attempts, operating = run_case(
            case, state=state, optimizer_params=opt, plant_params=validator.execution_params(opt, case["overrides"]),
            reference_load=load, reference_pv=pv, offset=offset, window=window,
            horizon=manifest["horizon_hours"], margin=margin, time_limit=manifest["time_limit_s"], out=out,
        )
        result = summarize(case, offset, attempts, operating)
        result["initial_state"] = asdict(initial_state)
        if case["source"] == "archive" and not case["overrides"]:
            result["archive_comparison"] = compare_archive(case, offset, operating, archive)
        summaries.append(result)
        print(case["id"], "certified", result["completed_hours"], "of", result["requested_hours"],
              "detected", result["detected_hours"], result["failure_reasons"], flush=True)

    summary = dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),
                   environment={"python": platform.python_version(), "numpy": np.__version__,
                                "scipy": scipy.__version__, "platform": platform.platform()},
                   clipping_tolerance_kw=CLIP_EPS_KW, archived_trace=ARCHIVED_TRACE.as_posix(),
                   cases=summaries)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pilot(args.manifest, args.out)


if __name__ == "__main__":
    main()
