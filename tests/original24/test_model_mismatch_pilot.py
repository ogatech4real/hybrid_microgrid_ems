"""Closed-loop regressions without running the real-solver pilot matrix."""
import json

import numpy as np
import pytest

from src.experiments import model_mismatch_pilot as pilot
from src.experiments import model_mismatch_validation as validator


def test_realised_state_history_and_separate_rejection(tmp_path):
    params, state = pilot.gate4f.build_case("P4")
    forecasts = []
    priors = []
    counts = []
    action = {"p_bat_ch_kw": 20.}

    def planner(prior, fl, fp, prm, **kwargs):
        priors.append(prior.battery.soc)
        counts.append(kwargs["history"].count)
        forecasts.append(tuple(fl))
        if len(priors) == 3:
            raise RuntimeError("targeted rejection")
        planned = prior.battery.soc + min(20., fp[0] - fl[0]) * prm.battery.eta_ch / prm.battery.e_kwh
        return dict(planned_soc=planned, planned_h2_kg=0.), action, {}

    def transition(**kwargs):
        return validator.run_transition(**kwargs, planner=planner)

    load = np.full(32, 40.)
    load[25:28] = 45.
    case = dict(id="test", policy="fixed_2kg", load_scale=1.05, hours=4, overrides={})
    attempts, operating = pilot.run_case(
        case, state=state, optimizer_params=params, plant_params=params,
        reference_load=load, reference_pv=np.full(32, 60.), offset=24,
        window=4, horizon=2, margin=0., time_limit=12., out=tmp_path, transition=transition,
    )
    assert forecasts == [(40., 40.), (45., 40.), (45., 40.)]
    assert counts == [0, 1, 2]
    assert priors == pytest.approx([.5, .5 + 18 * .95 / 400, .5 + (18 + 12.75) * .95 / 400])
    assert priors[1] == attempts[0]["cells"]["PA"]["next_state"]["battery"]["soc"]
    assert priors[1] != attempts[0]["cells"]["PR"]["next_state"]["battery"]["soc"]
    assert state.battery.soc == .5
    assert len(operating) == 2 and len(attempts) == 3
    assert operating[-1]["history_count"] == 2
    assert operating[-1]["clipping"]["clipped_kw"]["p_bat_ch_kw"] == pytest.approx(7.25)

    certified = [json.loads(line) for line in (tmp_path / "certified_attempts.jsonl").read_text().splitlines()]
    rejected, = [json.loads(line) for line in (tmp_path / "rejected_attempts.jsonl").read_text().splitlines()]
    assert [row["step_index"] for row in certified] == [24, 25]
    assert rejected["step_index"] == 26 and rejected["history_before"]["count"] == 2
    assert rejected["error"]["phase"] == "optimization"
    summary = pilot.summarize(case, 24, attempts, operating)
    assert summary["false_alarm_rate"] == 0
    assert summary["actual_clipping_hours_certified"] == 2
    assert summary["certification_failures"] == 1 and summary["completed_hours"] == 2
    assert summary["diagnostically_evaluable_hours"] == 2
