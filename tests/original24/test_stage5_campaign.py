import numpy as np
import pytest

from src.experiments import stage5_campaign as stage5


def test_lag24_is_strictly_past_and_nowcast_uses_only_current():
    load = np.arange(48., dtype=float)
    pv = np.zeros_like(load)
    for mode, expected in (("lag24", [2., 3., 4.]), ("nowcast", [26., 3., 4.])):
        original, _ = stage5.issue_forecast(load, pv, 26, 3, 0., mode=mode)
        changed = load.copy()
        changed[27:] += 1000
        if mode == "lag24":
            changed[26] += 1000
        altered, _ = stage5.issue_forecast(changed, pv, 26, 3, 0., mode=mode)
        assert original.tolist() == altered.tolist() == expected
    assert all(i < 26 for i in stage5.source_indices(26, 12, "lag24"))


def test_tank_activation_requires_executed_fill_and_consumption():
    witness = {"hour1_el_kw": 30., "hour1_production_kg": .5, "hour1_planned_kg": 2.5,
               "hour1_executed_kg": 2.5, "hour2_fc_kw": 12., "hour2_h2_consumed_kg": .65,
               "min_executed_headroom_kg": 0.}
    low = {"tank_kg": 2.5, "tank_witness": witness}
    high = {"tank_kg": 100., "tank_witness": dict(witness, hour1_executed_kg=2.8,
                                                   min_executed_headroom_kg=97.2)}
    assert stage5.tank_activation(low, high)
    assert not stage5.tank_activation(dict(low, tank_witness=dict(witness, hour1_executed_kg=2.4)), high)
    assert not stage5.tank_activation(dict(low, tank_witness=dict(witness, hour2_h2_consumed_kg=0.)), high)


def test_budget_caps_next_stage_and_refuses_calls_when_exhausted():
    budget = stage5.SolverBudget(3.)
    assert budget(lambda _model, _objective, limit: limit, None, None, 12.) == 3.
    budget.elapsed = 3.
    with pytest.raises(RuntimeError, match="budget exhausted"):
        budget(lambda *_: pytest.fail("called past cap"), None, None, 12.)


def test_descriptive_requires_the_three_independent_date_blocks():
    rows = [
        dict(date=d, contrast="factor:battery", left="left", right="right", eligible=True,
             **{f"delta_{key}": value for key in stage5.COMPARISON_METRICS})
        for d, value in zip(("Feb", "May", "Sep"), (1., 2., 3.))
    ]
    assert stage5.descriptive(rows)[0]["pooled"]["diesel_fuel_l"]["leave_one_block_out_mean_range"] == [1.5, 2.5]
    rows[1]["eligible"] = False
    assert stage5.descriptive(rows)[0]["pooled"] is None
