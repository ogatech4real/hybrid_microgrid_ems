from types import SimpleNamespace
from src.experiments.gate4g_boundary_audit import measure_pair, OFFSET, TARGET, POLICIES


def state(soc,h2):
    return SimpleNamespace(battery=SimpleNamespace(soc=soc),h2=SimpleNamespace(m_kg=h2))


def test_scope_is_two_policies_only():
    assert OFFSET==1200 and TARGET==1223
    assert POLICIES==('fixed_2kg','adaptive_release')


def test_forecast_reference_vs_forecast_induced_separate():
    action={'p_el_kw':12.,'p_fc_kw':0.,'p_bat_ch_kw':0.,'p_bat_dis_kw':0.}
    common={'action':action,'prior_soc':.6,'prior_h2_kg':1.,'planned':{'planned_soc':.6,'planned_h2_kg':1.},'step_index':1223}
    actual=(state(.58,.9),{'p_balance_error_kw':0.,'p_el_kw':10.},dict(common,load_kw=105.,pv_kw=20.))
    forecast=(state(.6,1.),{'p_balance_error_kw':0.,'p_el_kw':12.},dict(common,load_kw=100.,pv_kw=20.))
    row=measure_pair(actual,forecast)
    assert row['forecast_reference_mismatch']==0.
    assert row['forecast_induced_soc_delta'] < 0.
    assert row['forecast_net_error_kw']==5.
    assert row['actual_p_el_kw']==10.
    assert not row['exceeds_frozen_guard']


def test_guard_threshold_unchanged():
    action={'p_el_kw':0.}
    common={'action':action,'prior_soc':.6,'prior_h2_kg':1.,'planned':{'planned_soc':.6,'planned_h2_kg':1.},'step_index':1223}
    actual=(state(.6,.98),{'p_balance_error_kw':0.},dict(common,load_kw=100.,pv_kw=0.))
    forecast=(state(.6,.998),{'p_balance_error_kw':0.},dict(common,load_kw=100.,pv_kw=0.))
    assert measure_pair(actual,forecast)['exceeds_frozen_guard']
