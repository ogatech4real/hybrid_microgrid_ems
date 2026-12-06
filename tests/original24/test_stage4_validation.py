"""Focused Stage 4 routing and acceptance regressions without additional solves."""
from types import SimpleNamespace

import pytest

from src.controllers.gate3_executable_dispatch import Certification
from src.controllers.gate4_adaptive_reserve import ReserveDecision
from src.experiments import model_mismatch_validation as validation
from src.experiments import stage4_validation as stage4


@pytest.mark.parametrize("policy", stage4.gate4f.POLICIES)
@pytest.mark.parametrize("remaining", (1, 13))
def test_common_terminal_bands_only_in_final_window(monkeypatch, policy, remaining):
    def adapter(*args, **kwargs):
        sol = SimpleNamespace(action={}, planned=[{}], status="optimal",
                              primary_message="stub", secondary_message="stub")
        cert = Certification(False, 0., 0., "optimal")
        if policy == "adaptive_release":
            return sol, cert, ReserveDecision(0., 0., 0., False, False, 0., 0.)
        return sol, cert

    name = "optimize_adaptive_executable" if policy == "adaptive_release" else "optimize_executable"
    monkeypatch.setattr(validation.gate4f, name, adapter)
    params, state = stage4.initial_case(diesel_available=True)
    attempt = {"solver": {"stages": [], "raw_candidates": []}}
    validation.solve_dispatch(state, [50.], [0.], params, policy=policy, remaining=remaining,
                              history=validation.CausalReserveHistory(), time_limit=12.,
                              attempt=attempt, terminal_bands=stage4.MEASURED_BANDS)
    constraints = attempt["optimizer_constraints"]
    floor = "safety_h2_floor_kg" if policy == "adaptive_release" else "hard_terminal_h2_floor_kg"
    if remaining == 1:
        assert constraints[floor] == 3.245
        assert constraints["hard_terminal_h2_ceiling_kg"] == 3.255
        assert constraints["hard_terminal_soc_floor"] == .495
        assert constraints["hard_terminal_soc_ceiling"] == .505
    else:
        assert constraints[floor] == (1.75 if policy == "fixed_2kg" else 0.)
        assert "hard_terminal_h2_ceiling_kg" not in constraints


def test_witness_additional_gate_routes_attempt_to_rejections(tmp_path):
    params, state = stage4.initial_case(diesel_available=False)
    accepted, attempt = validation.run_transition(
        case_id="synthetic_check", step_index=0, state=state,
        optimizer_params=params, plant_params=params,
        forecast_loads=[0.], forecast_pvs=[0.], actual_load_kw=0., actual_pv_kw=0.,
        planner=lambda *args, **kwargs: ({"planned_soc": .5, "planned_h2_kg": 3.25}, {}, {}),
        attempt_path=tmp_path / "certified.jsonl", rejected_path=tmp_path / "rejected.jsonl",
        extra_checks=stage4.witness_checks,
    )
    assert accepted is None and not (tmp_path / "certified.jsonl").exists()
    assert (tmp_path / "rejected.jsonl").exists()
    assert "witness_positive_h2_use" in attempt["reason_codes"]
    assert all(check["passed"] for check in attempt["frozen_checks"].values())
