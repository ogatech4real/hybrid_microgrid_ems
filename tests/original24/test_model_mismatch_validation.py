"""Analytic one-hour regression tests. The real solver smoke is a separate CLI."""
import json
from dataclasses import asdict
from math import nextafter, inf

import pytest

from src.experiments import model_mismatch_validation as audit
from src.models import electrolyzer

ABS = 1e-9


def fixed_plan(action, soc, h2):
    def planner(*args, **kwargs):
        return dict(action, planned_soc=soc, planned_h2_kg=h2, predicted_unserved_kw=0.), action, {}
    return planner


def fixture(tmp_path, *, action, load, pv, soc=.5, h2=1., override=None, actual=None, **extra):
    opt, state = audit.gate4f.build_case("P4")
    state.h2.m_kg = 1.
    path = tmp_path / "attempts.jsonl"
    history = extra.pop("history", audit.CausalReserveHistory())
    accepted, attempt = audit.run_transition(
        case_id="analytical", step_index=0, state=state, optimizer_params=opt,
        plant_params=audit.execution_params(opt, override or {}),
        forecast_loads=[load], forecast_pvs=[pv],
        actual_load_kw=load if actual is None else actual, actual_pv_kw=pv,
        planner=fixed_plan(action, soc, h2), attempt_path=path, history=history, **extra,
    )
    saved, = map(json.loads, path.read_text().splitlines())
    assert saved["certified"] == (accepted is not None)
    assert history.count == int(accepted is not None)
    assert state.battery.soc == .5 and state.h2.m_kg == 1.
    return saved


@pytest.mark.parametrize(("direction", "load", "pv", "nominal_soc", "expected"), [
    ("ch", 40., 60., .5 + .95 * 20 / 400, -.0025),
    ("dis", 40., 20., .5 - 20 / .95 / 400, 20 / 400 * (1 / .95 - 1 / .90)),
])
@pytest.mark.parametrize("altered", [False, True])
def test_battery_direction(tmp_path, direction, load, pv, nominal_soc, expected, altered):
    command = f"p_bat_{direction}_kw"
    saved = fixture(tmp_path, action={command: 20.}, load=load, pv=pv, soc=nominal_soc,
                    override={f"battery.eta_{direction}": .90} if altered else {})
    diagnostics = saved["diagnostics"]
    assert diagnostics["parameter_response_detected"] == altered
    assert saved["certified"] == (not altered)
    effects = diagnostics["state_effects"]
    assert effects["soc"]["parameter_effect_reference"] == pytest.approx(expected if altered else 0., abs=ABS)
    assert effects["h2_kg"]["parameter_effect_reference"] == 0.
    assert all(cell["ledger"][command] == 20. for cell in saved["cells"].values())


@pytest.mark.parametrize("altered", [False, True])
def test_electrolyzer_efficiency(tmp_path, altered):
    production = 20 * .65 / 33.33
    saved = fixture(tmp_path, action={"u_el": 1, "p_el_kw": 20.}, load=40.,
                    pv=61. + .5 * production, h2=1. + production,
                    override={"electrolyzer.eta": .60} if altered else {})
    effects = saved["diagnostics"]["state_effects"]
    expected = 20 * (.60 - .65) / 33.33 if altered else 0.
    assert effects["h2_kg"]["parameter_effect_reference"] == pytest.approx(expected, abs=ABS)
    ledgers = {key: cell["ledger"] for key, cell in saved["cells"].items()}
    assert ledgers["PR"]["p_comp_kw"] - ledgers["MR"]["p_comp_kw"] == pytest.approx(.5 * expected, abs=ABS)
    assert all(l["p_el_kw"] == 20. and l["u_el"] == 1. for l in ledgers.values())
    assert saved["certified"] == (not altered)


@pytest.mark.parametrize(("plant_min", "supply_for", "executed"), [
    (10., 10., 10.), (11., 10., 0.), (11., 11., 11.),
])
def test_minimum_enforcement(tmp_path, monkeypatch, plant_min, supply_for, executed):
    calls = []
    enforce = electrolyzer.enforce

    def observe(power, commitment, prev, params, **kwargs):
        result = enforce(power, commitment, prev, params, **kwargs)
        calls.append((params.p_kw_min, power, *result))
        return result

    monkeypatch.setattr(electrolyzer, "enforce", observe)
    saved = fixture(tmp_path, action={"u_el": 1, "p_el_kw": 10.}, load=40.,
                    pv=41. + supply_for * (1. + .5 * .65 / 33.33), h2=1. + 10 * .65 / 33.33,
                    override={"electrolyzer.p_kw_min": plant_min},
                    injected_fault="synthetic minimum-power intervention" if plant_min == 11. else None)
    assert calls == [(10., 10., 10., 1)] * 2 + [(plant_min, 10., plant_min, 1)] * 2
    assert saved["cells"]["PR"]["ledger"]["p_el_kw"] == pytest.approx(executed, abs=ABS)
    assert saved["cells"]["PA"]["ledger"]["u_el"] == int(executed > 0)
    effects = saved["diagnostics"]["state_effects"]
    assert effects["h2_kg"]["parameter_effect_reference"] == pytest.approx((executed - 10.) * .65 / 33.33, abs=ABS)
    assert saved["diagnostics"]["parameter_response_detected"] == (plant_min == 11.)
    assert saved["certified"] == (plant_min == 10.)


@pytest.mark.parametrize("altered", [False, True])
def test_forecast_only_and_combined(tmp_path, altered):
    saved = fixture(tmp_path, action={"p_bat_ch_kw": 20.}, load=40., pv=60., actual=42.,
                    soc=.5 + .95 * 20 / 400, override={"battery.eta_ch": .90} if altered else {},
                    injected_fault="forecast plus battery" if altered else "forecast only")
    assert saved["injected_fault"] == ("forecast plus battery" if altered else "forecast only")
    diagnostics = saved["diagnostics"]
    effects = diagnostics["state_effects"]["soc"]
    assert effects["forecast_effect_matched"] == pytest.approx(-.00475, abs=ABS)
    assert effects["parameter_effect_reference"] == pytest.approx(-.0025 if altered else 0., abs=ABS)
    assert effects["parameter_effect_actual"] == pytest.approx(-.00225 if altered else 0., abs=ABS)
    assert effects["interaction"] == pytest.approx(.00025 if altered else 0., abs=ABS)
    assert abs(effects["closure_error"]) <= ABS
    assert diagnostics["parameter_response_detected"] == altered
    assert saved["certified"] == (not altered)


def test_matched_rejection_is_not_parameter_detection(tmp_path):
    saved = fixture(tmp_path, action={"u_el": 1, "p_el_kw": 10.}, load=40.,
                    pv=51. + .5 * 10 * .65 / 33.33 - 1e-5, h2=1. + 10 * .65 / 33.33)
    assert not saved["certified"]
    assert saved["reason_codes"] == ["PR_h2_kg_from_plan"]
    assert not saved["diagnostics"]["parameter_response_detected"]
    assert saved["diagnostics"]["state_effects"]["h2_kg"]["matched_plan_residual"] < -.19


@pytest.mark.parametrize("limit", [audit.STATE_LIMIT, audit.BALANCE_LIMIT_KW])
def test_threshold_is_strict(limit):
    assert audit.threshold_check(nextafter(limit, 0.), limit)["passed"]
    assert audit.threshold_check(limit, limit)["passed"]
    assert not audit.threshold_check(nextafter(limit, inf), limit)["passed"]
    assert not audit.threshold_check(float("nan"), limit)["passed"]


def test_parameter_copy_and_validation():
    opt, state = audit.gate4f.build_case("P4")
    original = asdict(opt)
    plant = audit.execution_params(opt, {"electrolyzer.p_kw_min": 11.})
    assert plant is not opt and plant.battery is not opt.battery
    assert audit.check_params(opt, plant, state) == {"electrolyzer.p_kw_min": {"optimizer": 10., "plant": 11.}}
    plant.dt_h = .5
    with pytest.raises(ValueError, match="timestep"):
        audit.check_params(opt, plant, state)
    with pytest.raises(ValueError, match="Unsupported"):
        audit.execution_params(opt, {"hydrogen.tank_kg": 99.})
    bad = audit.execution_params(opt, {"battery.eta_ch": 1.01})
    with pytest.raises(ValueError, match="efficiencies"):
        audit.check_params(opt, bad, state)
    assert asdict(opt) == original


def test_routing_and_successful_history_after_log(tmp_path, monkeypatch):
    opt, state = audit.gate4f.build_case("P4")
    action = {"p_bat_ch_kw": 20.}
    seen = []
    step = audit.step
    history = audit.CausalReserveHistory()
    path = tmp_path / "result.jsonl"
    plan = fixed_plan(action, .5 + .95 * 20 / 400, 0.)

    def planner(prior, loads, pvs, params, **kwargs):
        assert asdict(prior) == asdict(state) and prior is not state
        assert params == opt and params is not opt
        assert loads == (40.,) and pvs == (60.,)
        return plan()

    def execute(prior, load, pv, issued, params):
        assert asdict(prior) == asdict(state) and prior is not state
        assert issued == action and issued is not action and history.count == 0
        assert not path.exists()
        seen.append((load, pv, params))
        return step(prior, load, pv, issued, params)

    monkeypatch.setattr(audit, "step", execute)
    accepted, _ = audit.run_transition(
        case_id="routing", step_index=0, state=state, optimizer_params=opt,
        plant_params=opt, forecast_loads=[40.], forecast_pvs=[60.],
        actual_load_kw=42., actual_pv_kw=60., planner=planner, attempt_path=path, history=history,
    )
    assert [(load, pv) for load, pv, _ in seen] == [(40., 60.), (42., 60.)] * 2
    assert seen[0][2] is seen[1][2] and seen[2][2] is seen[3][2] and seen[0][2] is not seen[2][2]
    assert accepted[1]["p_bat_ch_kw"] == 18.
    assert history.count == 1 and json.loads(path.read_text())["certified"]


@pytest.mark.parametrize("failure", ["solver", "branch", "nonfinite"])
def test_attempt_is_saved_on_failure(tmp_path, monkeypatch, failure):
    opt, state = audit.gate4f.build_case("P4")
    path = tmp_path / "failures.jsonl"
    history = audit.CausalReserveHistory()
    step = audit.step
    count = 0

    def planner(*args, **kwargs):
        if failure == "solver":
            raise RuntimeError("solver rejected")
        return fixed_plan({}, .5, 0.)()

    def execute(*args):
        nonlocal count
        count += 1
        if count == 3 and failure == "branch":
            raise ArithmeticError("PR rejected")
        next_state, ledger = step(*args)
        if count == 3 and failure == "nonfinite":
            ledger["p_balance_error_kw"] = float("nan")
        return next_state, ledger

    monkeypatch.setattr(audit, "step", execute)
    accepted, _ = audit.run_transition(
        case_id="failure", step_index=0, state=state, optimizer_params=opt,
        plant_params=opt, forecast_loads=[40.], forecast_pvs=[40.],
        actual_load_kw=40., actual_pv_kw=40., planner=planner, attempt_path=path, history=history,
    )
    assert accepted is None and history.count == 0
    saved, = map(json.loads, path.read_text().splitlines())
    assert not saved["certified"] and saved["diagnostics"] is None
    if failure == "solver":
        assert saved["error"]["phase"] == "optimization" and not saved["cells"]
    else:
        assert saved["cells"]["PR"]["error"]
        assert saved["cells"]["PA"]["ledger"] is not None
        if failure == "nonfinite":
            assert saved["cells"]["PR"]["ledger"]["p_balance_error_kw"] == "nan"


def test_write_failure_prevents_history_commit(tmp_path, monkeypatch):
    history = audit.CausalReserveHistory()

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(audit, "write_attempt", fail)
    with pytest.raises(OSError, match="disk full"):
        fixture(tmp_path, action={}, load=40., pv=40., history=history)
    assert history.count == 0


def test_actual_only_detection_can_certify(tmp_path):
    saved = fixture(tmp_path, action={"p_bat_ch_kw": 20.}, load=40., pv=40.,
                    actual=20., override={"battery.eta_ch": .90})
    effects = saved["diagnostics"]["state_effects"]["soc"]
    assert not effects["reference_detection"] and effects["actual_detection"]
    assert effects["parameter_effect_actual"] == pytest.approx(-.0025, abs=ABS)
    assert saved["diagnostics"]["parameter_response_detected"] and saved["certified"]


@pytest.mark.parametrize("policy", ["fixed_2kg", "adaptive_release"])
def test_policy_and_terminal_constraints_use_optimizer_params(tmp_path, monkeypatch, policy):
    from src.controllers.gate3_executable_dispatch import Certification
    from src.controllers.gate4_adaptive_reserve import ReserveDecision
    from types import SimpleNamespace

    opt, state = audit.gate4f.build_case("P4")
    original_constraints = audit.gate4f.terminal_constraints
    calls = []

    def constraints(params, selected_policy, reserve, remaining):
        calls.append("constraints")
        assert params.battery.eta_ch == .95 and selected_policy == policy
        return original_constraints(params, selected_policy, reserve, remaining)

    def optimize(prior, fl, fp, params, **kwargs):
        calls.append("adapter")
        assert params.battery.eta_ch == .95 and "hard_terminal_soc_floor" in kwargs
        if policy == "adaptive_release":
            assert kwargs["history"].count == 0 and "hard_terminal_h2_floor_kg" not in kwargs
        else:
            assert kwargs["hard_terminal_h2_floor_kg"] == 1.75
        sol = SimpleNamespace(status="optimal", planned=[{"planned_soc": .5, "planned_h2_kg": 0.}],
                              action={}, primary_message="stub", secondary_message="stub")
        cert = Certification(False, 0., 0., "optimal")
        if policy == "adaptive_release":
            return sol, cert, ReserveDecision(0., 0., 0., False, False, 0., 0.)
        return sol, cert

    monkeypatch.setattr(audit.gate4f, "terminal_constraints", constraints)
    name = "optimize_adaptive_executable" if policy == "adaptive_release" else "optimize_executable"
    monkeypatch.setattr(audit.gate4f, name, optimize)
    accepted, attempt = audit.run_transition(
        case_id="policy_routing", step_index=0, state=state, optimizer_params=opt,
        plant_params=audit.execution_params(opt, {"battery.eta_ch": .90}),
        forecast_loads=[40.], forecast_pvs=[40.], actual_load_kw=40., actual_pv_kw=40.,
        policy=policy, remaining=1, attempt_path=tmp_path / "routing.jsonl",
    )
    assert calls == ["constraints", "adapter"]
    assert accepted is not None and not attempt["diagnostics"]["parameter_response_detected"]
