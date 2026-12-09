"""Targeted Gate 4F dispatch replay. Run from the repository root."""
import csv
import json
import platform
from dataclasses import asdict
from functools import wraps
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import pandas as pd
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.controllers import milp_deterministic as milp
from src.experiments import gate4f_forecast_consistency as gate4f
from src.sim import microgrid_simulator as plant


OUT = Path(__file__).resolve().parent
FROZEN = Path("evidence/original_24h/gate4f_forecast_consistency")
TARGETS = (
    (1200, 1223, "fixed_2kg"),
    (1200, 1223, "adaptive_release"),
    (3200, 3221, "fixed_2kg"),
    (5200, 5223, "adaptive_release"),
)
OPTIMIZERS = {
    "fixed_2kg": gate4f.optimize_executable,
    "adaptive_release": gate4f.optimize_adaptive_executable,
}
FROZEN_TOL = 1e-5


def instrument_optimizer(optimize, args, kwargs, tolerance=None):
    stages = []
    solve = milp._LP.solve
    raw_optimize = milp.optimize

    def capture(model, objective, time_limit):
        result = solve(model, objective, time_limit)
        values = dict(zip(model.names, map(float, result.x))) if result.x is not None else None
        upper_bounds = [
            hi for coeff, lo, hi in model.rows
            if coeff and all(model.names[index].startswith("shed[") for index in coeff)
            and lo == -np.inf and np.isfinite(hi)
        ]
        stages.append({
            "stage": ("reliability" if not upper_bounds else "fuel"),
            "status_code": int(result.status),
            "message": result.message,
            "objective": None if result.fun is None else float(result.fun),
            "shed_cap_kwh": upper_bounds[0] if upper_bounds else None,
            "shed_total_kwh": None if values is None else args[3].dt_h * sum(
                value for name, value in values.items() if name.startswith("shed[")
            ),
            "first_hour_primal": None if values is None else {
                name: value for name, value in values.items() if name.endswith("[0]")
            },
        })
        return result

    def trial_optimizer(*inner_args, **inner_kwargs):
        return raw_optimize(*inner_args, **inner_kwargs, reliability_tolerance_kwh=tolerance)

    with patch.object(milp._LP, "solve", capture):
        if tolerance is not None:
            kwargs = dict(kwargs, _optimizer=trial_optimizer)
        solution, certificate, *decision = optimize(*args, **kwargs)

    selected = stages[-1]
    if decision and not decision[0].emergency_released:
        selected = stages[1]
    return (solution, certificate, *decision), {
        "status": solution.status,
        "adapter_certificate": asdict(certificate),
        "reserve_decision": asdict(decision[0]) if decision else None,
        "planned": solution.planned[0],
        "command": solution.action,
        "stages": stages,
        "selected_stage2_index": stages.index(selected),
    }


def capture_execution(state, load, pv, action, params, planned):
    observed = {}

    def trace(frame, event, arg):
        if event == "return":
            observed.update({
                key: frame.f_locals.get(key) for key in
                ("supply", "required_reduction", "new_p_el", "min_on", "balance_excess")
            })
        return trace

    def trace_entry(frame, event, arg):
        return trace if frame.f_code is plant.step.__code__ else None

    previous_trace = sys.gettrace()
    sys.settrace(trace_entry)
    try:
        next_state, ledger = plant.step(state, load, pv, action, params)
    finally:
        sys.settrace(previous_trace)
    return next_state, ledger, {
        "ledger": ledger,
        "execution_intermediates": observed,
        "soc_residual": next_state.battery.soc - planned["planned_soc"],
        "h2_residual_kg": next_state.h2.m_kg - planned["planned_h2_kg"],
    }


def checks(real, reference):
    return {
        "abs(actual.p_balance_error_kw) > 1e-6": abs(real["ledger"]["p_balance_error_kw"]) > 1e-6,
        "abs(reference.p_balance_error_kw) > 1e-6": abs(reference["ledger"]["p_balance_error_kw"]) > 1e-6,
        "max(abs(reference SOC residual), abs(reference H2 residual)) > 1e-3": max(
            abs(reference["soc_residual"]), abs(reference["h2_residual_kg"])
        ) > 1e-3,
    }


def finish_diagnostics(item):
    item["gate4f_guard_predicates"] = checks(item["actual"], item["reference"])
    selected = item["stages"][item["selected_stage2_index"]]["first_hour_primal"]
    params = item["params"]
    el = params["electrolyzer"]
    aux = el["aux_beta_kw"] * selected["ue[0]"] + (
        el["aux_alpha_kw_per_kgph"] * el["eta"] / params["hydrogen"]["lhv_kwh_per_kg"]
        * selected["el[0]"]
    )
    ledger = item["reference"]["ledger"]
    item["planned_reference_balance_without_shed_kw"] = (
        ledger["pv_kw"] + selected["dis[0]"] + selected["fc[0]"] + selected["dg[0]"]
        - ledger["load_kw"] - selected["ch[0]"] - selected["el[0]"] - aux
        - selected["curt[0]"] - selected["dump[0]"]
    )
    item["planned_reference_balance_with_shed_kw"] = (
        item["planned_reference_balance_without_shed_kw"] + selected["shed[0]"]
    )


def replay(params, load, pv, offset, target, policy, frozen_trace):
    solve_args = []
    executions = []
    boundary = {}
    name = OPTIMIZERS[policy].__name__
    optimize = OPTIMIZERS[policy]

    @wraps(optimize)
    def capture_optimize(*args, **kwargs):
        if offset + len(executions) // 2 != target:
            return optimize(*args, **kwargs)
        solve_args.extend((args, kwargs))
        original_result, diagnostic = instrument_optimizer(optimize, args, kwargs)
        boundary.update(diagnostic)
        return original_result

    def capture_step(state, demand, solar, action, prm):
        branch = "actual" if len(executions) % 2 == 0 else "reference"
        if offset + len(executions) // 2 == target:
            next_state, ledger, boundary[branch] = capture_execution(
                state, demand, solar, action, prm, boundary["planned"]
            )
        else:
            next_state, ledger = plant.step(state, demand, solar, action, prm)
        executions.append((float(demand), float(solar)))
        return next_state, ledger

    stressed_load, stressed_pv = gate4f.stress_trajectories(load, pv, 1.05, 1.)
    with patch.object(gate4f, name, capture_optimize), patch.object(gate4f, "step", capture_step):
        result, records = gate4f.run_case(
            params, stressed_load, stressed_pv, offset, policy, 12.,
            forecast_loads=load, forecast_pvs=pv,
        )
    assert result["status"] == "STOPPED_UNCERTIFIED" and result["completed_steps"] == target - offset, result
    assert len(executions) == 2 * (len(records) + 1)
    assert [r["step_index"] for r in records] == [int(r["step_index"]) for r in frozen_trace]
    boundary.update(
        offset=offset, step_index=target, policy=policy, outcome=result,
        prior_state=asdict(solve_args[0][0]), params=asdict(params),
        optimization_constraints={k: v for k, v in solve_args[1].items() if k != "history"},
        max_prefix_abs_delta={
            key: max(abs(float(a[key]) - float(b[key])) for a, b in zip(records, frozen_trace))
            for key in ("soc", "h2_kg", "diesel_fuel_l", "forecast_reference_mismatch")
        },
    )
    finish_diagnostics(boundary)

    if target == 1223:
        boundary["counterfactuals"] = []
        args, kwargs = solve_args
        for tolerance in (0., FROZEN_TOL / 2):
            (solution, *_), trial = instrument_optimizer(optimize, args, kwargs, tolerance)
            trial.update(params=boundary["params"], stage2_tolerance_kwh=tolerance)
            for branch, (demand, solar) in zip(("actual", "reference"), executions[-2:]):
                _, _, trial[branch] = capture_execution(
                    args[0], demand, solar, solution.action, params, solution.planned[0]
                )
            finish_diagnostics(trial)
            del trial["params"]
            boundary["counterfactuals"].append(trial)
    return boundary


def main():
    params, _ = gate4f.build_case("P4")
    _, load, pv = gate4f.load_case(profile="evening_peak")
    with (FROZEN / "gate4f_dispatch_trace.csv").open(newline="", encoding="utf-8") as file:
        frozen = list(csv.DictReader(file))
    cases = []
    for offset, target, policy in TARGETS:
        case = replay(params, load, pv, offset, target, policy, [
            row for row in frozen if row["stress"] == "load_plus_5pct"
            and int(row["offset"]) == offset and row["policy"] == policy
        ])
        cases.append(case)
        print(case["outcome"]["failure"], policy, flush=True)
    evidence = {
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__},
        "stress": "load_plus_5pct", "baseline_stage2_tolerance_kwh": FROZEN_TOL, "cases": cases,
    }
    (OUT / "dispatch_boundaries.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
