import inspect
from src.experiments import gate4f_forecast_consistency as g


def test_original_experiment_scope_preserved():
    assert len(g.OFFSETS)*len(g.STRESSES)*len(g.POLICIES)==36
    assert g.MARGIN_KW==.0001


def test_replay_separates_forecast_reference_and_realised_difference():
    src=inspect.getsource(g.run_case)
    assert 'forecast_state,forecast_ledger=step(state,float(fl[0]),float(fp[0]),sol.action,prm)' in src
    assert 'model_mismatch>1e-3' in src
    assert 'or mismatch>1e-3' not in src
    assert 'forecast_induced_soc_delta' in src
    assert 'forecast_induced_h2_delta_kg' in src


def test_actual_dispatch_and_causal_history_unchanged():
    src=inspect.getsource(g.run_case)
    assert 'step(state,float(loads[t]),float(pvs[t]),sol.action,prm)' in src
    assert src.index('history.observe_completed_hour')>src.index('next_state,ledger=step(')
    assert 'Non-executable fuel cell command' in src


def test_incomplete_triplets_still_rejected():
    import pytest
    with pytest.raises(ValueError,match='Incomplete'):
        g.paired_admissibility([])
