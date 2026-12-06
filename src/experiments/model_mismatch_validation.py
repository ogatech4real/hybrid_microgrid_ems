"""Opt-in single-transition model-mismatch validation for the original P4 plant."""
from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from unittest.mock import patch

from src.controllers import milp_deterministic as milp
from src.controllers.gate4_adaptive_reserve import CausalReserveHistory
from src.experiments import gate4f_forecast_consistency as gate4f
from src.sim.microgrid_simulator import step, validate

STATE_LIMIT = 1e-3
BALANCE_LIMIT_KW = 1e-6
IDENTITY_LIMIT = 1e-9
ALLOWED_FIELDS = {
    "battery.eta_ch", "battery.eta_dis", "electrolyzer.eta", "electrolyzer.p_kw_min",
}
EXPECTED_ERRORS = (ArithmeticError, RuntimeError, ValueError, TypeError, KeyError)


def execution_params(optimizer_params, overrides):
    """Build an independent plant parameter tree for a named intervention."""
    plant = deepcopy(optimizer_params)
    for name, value in overrides.items():
        if name not in ALLOWED_FIELDS:
            raise ValueError(f"Unsupported plant intervention: {name}")
        group, field = name.split(".")
        setattr(getattr(plant, group), field, float(value))
    return plant


def check_params(opt, plant, state):
    validate(opt, state)
    validate(plant, state)
    if opt.dt_h != plant.dt_h:
        raise ValueError("Optimizer and execution timestep must match")
    differences = {}
    for group, nominal in asdict(opt).items():
        if group == "dt_h":
            continue
        for field, value in nominal.items():
            altered = getattr(getattr(plant, group), field)
            if altered != value:
                name = f"{group}.{field}"
                if name not in ALLOWED_FIELDS:
                    raise ValueError(f"Unsupported plant intervention: {name}")
                differences[name] = {"optimizer": value, "plant": altered}
    return differences


def solve_dispatch(state, fl, fp, opt, *, policy, remaining, history, time_limit, attempt,
                   terminal_bands=None, reliability_tolerance_kwh=None, stage_runner=None):
    """Call the original policy and observe its solver stages in serial."""
    solve = milp._LP.solve
    raw_candidates = attempt["solver"]["raw_candidates"]
    stages = attempt["solver"]["stages"]

    first_stage = 0

    def capture_stage(model, objective, limit):
        result = solve(model, objective, limit) if stage_runner is None else stage_runner(solve, model, objective, limit)
        primal = None
        shed_total = None
        if result.x is not None:
            primal = {
                name: float(value) for name, value in zip(model.names, result.x)
                if name.endswith("[0]")
            }
            shed_total = opt.dt_h * sum(
                float(value) for name, value in zip(model.names, result.x)
                if name.startswith("shed[")
            )
        shed_cap = next((float(hi) for terms, lo, hi in model.rows if terms and lo == -float("inf")
                         and isfinite(hi) and all(model.names[i].startswith("shed[") for i in terms)), None)
        stages.append(dict(shed_cap_kwh=shed_cap, stage="reliability" if len(stages) == first_stage else "fuel",
                           status_code=int(result.status), message=str(result.message),
                           first_hour_primal=primal, shed_total_kwh=shed_total))
        return result

    def capture_optimizer(*args, **kwargs):
        nonlocal first_stage
        first_stage = len(stages)
        if reliability_tolerance_kwh is not None:
            kwargs["reliability_tolerance_kwh"] = reliability_tolerance_kwh
        solution = milp.optimize(*args, **kwargs)
        raw_candidates.append(dict(stage_indices=list(range(first_stage, len(stages))),
                                   action=deepcopy(solution.action), plan=deepcopy(solution.planned[0])))
        return solution

    constraints = gate4f.terminal_constraints(opt, policy, history.reserve_kg, remaining)
    if terminal_bands is not None and remaining <= gate4f.HORIZON:
        soc_lo, soc_hi = terminal_bands["soc"]
        h2_lo, h2_hi = terminal_bands["h2_kg"]
        constraints.update(hard_terminal_soc_floor=soc_lo, hard_terminal_soc_ceiling=soc_hi,
                           hard_terminal_h2_floor_kg=max(h2_lo, constraints["hard_terminal_h2_floor_kg"]),
                           hard_terminal_h2_ceiling_kg=h2_hi)
    if policy == "adaptive_release":
        adaptive_floor = terminal_bands["h2_kg"][0] if (
            terminal_bands is not None and remaining <= gate4f.HORIZON
        ) else 0.
        constraints.pop("hard_terminal_h2_floor_kg")
        optimizer = gate4f.optimize_adaptive_executable
        constraints.update(history=deepcopy(history), safety_h2_floor_kg=adaptive_floor)
    else:
        optimizer = gate4f.optimize_executable

    attempt["optimizer_constraints"] = {key: value for key, value in constraints.items() if key != "history"}
    with patch.object(milp._LP, "solve", capture_stage):
        sol, certificate, *decision = optimizer(
            state, fl, fp, opt, _optimizer=capture_optimizer, time_limit_s=time_limit, **constraints,
        )
    attempt["solver"].update(status=sol.status, primary_message=sol.primary_message,
                             secondary_message=sol.secondary_message,
                             selected_candidate=int(bool(decision and decision[0].emergency_released)))
    if decision:
        attempt["reserve_decision"] = asdict(decision[0])
    return sol.planned[0], sol.action, asdict(certificate)


def state_effects(plan, cells):
    effects = {}
    for channel, field in (("soc", "planned_soc"), ("h2_kg", "planned_h2_kg")):
        mr, ma, pr, pa = (cells[name]["ledger"][channel] for name in ("MR", "MA", "PR", "PA"))
        matched = mr - plan[field]
        forecast = ma - mr
        reference = pr - mr
        actual = pa - ma
        interaction = actual - reference
        total = pa - plan[field]
        reference_residual = pr - plan[field]
        effects[channel] = dict(
            matched_plan_residual=matched, forecast_effect_matched=forecast,
            parameter_effect_reference=reference, parameter_effect_actual=actual,
            interaction=interaction, total_residual=total, forecast_effect_plant=pa - pr,
            reference_plan_residual=reference_residual,
            closure_error=total - (matched + forecast + reference + interaction),
            reference_detection=abs(reference) > STATE_LIMIT,
            actual_detection=abs(actual) > STATE_LIMIT,
        )
    return effects


def error_record(exc):
    return {"type": type(exc).__name__, "message": str(exc)}


def json_values(value):
    """Retain invalid numeric evidence with strict JSON representations."""
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_values(item) for item in value]
    return value


def write_attempt(path, attempt):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(json_values(attempt), allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def run_transition(*, case_id, step_index, state, optimizer_params, plant_params,
                   forecast_loads, forecast_pvs, actual_load_kw, actual_pv_kw, attempt_path,
                   policy="fixed_2kg", remaining=24, time_limit=12., planning_margin_kw=0.,
                   injected_fault=None, history=None, planner=solve_dispatch, rejected_path=None, extra_checks=None,
                   compact_certified=None):
    """Return the certified PA transition, or None, plus the durable attempt."""
    history = CausalReserveHistory() if history is None else history
    opt, plant = deepcopy(optimizer_params), deepcopy(plant_params)
    prior = deepcopy(state)
    fl, fp = tuple(map(float, forecast_loads)), tuple(map(float, forecast_pvs))
    reference = (fl[0], fp[0]) if fl and fp else None
    actual = (float(actual_load_kw), float(actual_pv_kw))
    attempt = dict(
        case_id=case_id, step_index=step_index, policy=policy, remaining=remaining,
        prior=asdict(prior), optimizer_params=asdict(opt), plant_params=asdict(plant),
        forecast={"load_kw": fl, "pv_kw": fp, "margin_kw": planning_margin_kw},
        actual={"load_kw": actual[0], "pv_kw": actual[1]},
        injected_fault=injected_fault, parameter_overrides=None,
        history_before=dict(count=history.count, error_ratio=history.error_ratio, reserve_kg=history.reserve_kg),
        solver={"status": None, "stages": [], "raw_candidates": []},
        plan=None, issued_action=None, adapter_certificate=None, cells={},
        error=None, diagnostics=None, frozen_checks={}, evidence_checks={},
        thresholds={"state": STATE_LIMIT, "balance_kw": BALANCE_LIMIT_KW,
                    "identity": IDENTITY_LIMIT, "fuel_cell_min_kw": plant.fuelcell.p_kw_min},
    )
    phase = "validation"
    accepted = None
    try:
        attempt["parameter_overrides"] = check_params(opt, plant, prior)
        if policy not in gate4f.POLICIES:
            raise ValueError(f"Unknown policy: {policy}")
        if (reference is None or len(fl) != len(fp) or
                any(not isfinite(x) or x < 0 for x in (*fl, *fp, *actual)) or
                not isfinite(planning_margin_kw) or not 0 <= planning_margin_kw <= fl[0]):
            raise ValueError("Invalid transition inputs or planning margin")

        phase = "optimization"
        plan, action, certificate = planner(
            deepcopy(prior), fl, fp, opt, policy=policy, remaining=remaining,
            history=deepcopy(history), time_limit=time_limit, attempt=attempt,
        )
        attempt.update(plan=deepcopy(plan), issued_action=deepcopy(action),
                       adapter_certificate=deepcopy(certificate))

        phase = "execution"
        next_states = {}
        for name, inputs, params in (("MR", reference, opt), ("MA", actual, opt),
                                     ("PR", reference, plant), ("PA", actual, plant)):
            cell = {"inputs_kw": inputs, "ledger": None, "next_state": None, "error": None}
            attempt["cells"][name] = cell
            try:
                next_state, ledger = step(deepcopy(prior), *inputs, deepcopy(action), params)
                cell.update(ledger=ledger, next_state=asdict(next_state))
                validate(params, next_state)
                if any(not isfinite(value) for value in ledger.values()):
                    raise ArithmeticError("Nonfinite execution ledger")
                next_states[name] = next_state
            except EXPECTED_ERRORS as exc:
                cell["error"] = error_record(exc)

        phase = "certification"
        cells = attempt["cells"]
        frozen = attempt["frozen_checks"]
        evidence = attempt["evidence_checks"]
        for name in cells:
            ledger = cells[name]["ledger"]
            value = None if ledger is None else abs(ledger["p_balance_error_kw"])
            target = frozen if name in {"PR", "PA"} else evidence
            target[f"{name}_balance"] = threshold_check(value, BALANCE_LIMIT_KW)
        pa = cells["PA"]["ledger"]
        observed_fc = None if pa is None else pa["p_fc_kw"]
        frozen["PA_fuel_cell_minimum"] = dict(
            value=observed_fc, threshold=plant.fuelcell.p_kw_min,
            passed=not action.get("u_fc", 0) or (
                observed_fc is not None and observed_fc >= plant.fuelcell.p_kw_min),
        )
        pr = cells["PR"]["ledger"]
        for channel, field in (("soc", "planned_soc"), ("h2_kg", "planned_h2_kg")):
            residual = None if pr is None else abs(pr[channel] - plan[field])
            frozen[f"PR_{channel}_from_plan"] = threshold_check(residual, STATE_LIMIT)
        evidence["complete_finite_cells"] = {"passed": len(next_states) == 4}
        evidence["finite_plan_state"] = {
            "passed": all(isfinite(plan[key]) for key in ("planned_soc", "planned_h2_kg"))
        }
        if all(check["passed"] for check in evidence.values()):
            effects = state_effects(plan, cells)
            attempt["diagnostics"] = dict(
                state_effects=effects,
                parameter_response_detected=any(
                    value["reference_detection"] or value["actual_detection"] for value in effects.values()
                ),
                electrolyzer_observation={
                    name: dict(request_kw=action.get("p_el_kw", 0.), executed_kw=cell["ledger"]["p_el_kw"],
                               requested_on=bool(action.get("u_el", 0)), executed_on=bool(cell["ledger"]["u_el"]))
                    for name, cell in cells.items()
                },
            )
            evidence["attribution_identity"] = {
                "passed": all(abs(value["closure_error"]) <= IDENTITY_LIMIT for value in effects.values())
            }
        if all(check["passed"] for check in (*frozen.values(), *evidence.values())):
            if extra_checks is not None:
                evidence.update(extra_checks(attempt))
            if all(check["passed"] for check in evidence.values()):
                accepted = (next_states["PA"], cells["PA"]["ledger"])
    except EXPECTED_ERRORS as exc:
        attempt["error"] = dict(phase=phase, **error_record(exc))

    attempt["certified"] = accepted is not None
    attempt["reason_codes"] = [
        name for checks in (attempt["frozen_checks"], attempt["evidence_checks"])
        for name, check in checks.items() if not check["passed"]
    ]
    if attempt["error"] is not None:
        attempt["reason_codes"].append(f"{attempt['error']['phase']}_error")
    destination = rejected_path if accepted is None and rejected_path is not None else attempt_path
    payload = compact_certified(attempt) if accepted is not None and compact_certified else attempt
    write_attempt(destination, payload)
    if accepted is not None:
        history.observe_completed_hour(
            predicted_net_load_kw=fl[0] - fp[0] - planning_margin_kw,
            actual_load_kw=actual[0], actual_pv_kw=actual[1],
        )
    return accepted, attempt


def threshold_check(value, threshold):
    return dict(value=value, threshold=threshold,
                passed=value is not None and isfinite(value) and value <= threshold)


def baseline_smoke(out):
    """One first-hour matched-parameter solve from the archived nominal FIX case."""
    t = 1200
    opt, state = gate4f.build_case("P4")
    _, load, pv = gate4f.load_case(profile="evening_peak")
    fl, fp = gate4f.planning_inputs(load, pv, t, gate4f.HORIZON, gate4f.MARGIN_KW)
    return run_transition(
        case_id="nominal_1200_fix", step_index=t, state=state, optimizer_params=opt,
        plant_params=execution_params(opt, {}), forecast_loads=fl, forecast_pvs=fp,
        actual_load_kw=load[t], actual_pv_kw=pv[t], attempt_path=out,
        planning_margin_kw=gate4f.MARGIN_KW,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-smoke", action="store_true", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    accepted, attempt = baseline_smoke(args.out)
    print(json.dumps(dict(certified=attempt["certified"], reasons=attempt["reason_codes"],
                          diagnostics=attempt["diagnostics"]), indent=2))
    return 0 if accepted is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
