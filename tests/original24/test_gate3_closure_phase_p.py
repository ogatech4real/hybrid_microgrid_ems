import pytest
from src.experiments.gate3_closure_phase_p import identify_clip_cause, audit, SELECTED, POLICIES


def ledger(el=2., requested=3.):
    return dict(p_el_requested_kw=requested,p_el_kw=el,p_comp_kw=.1,p_pv_used_kw=3.,
      p_dg_kw=0.,p_fc_kw=0.,p_bat_dis_kw=0.,p_bat_ch_kw=0.,p_unserved_kw=0.,p_balance_error_kw=0.)

def test_clipping_is_nonnegative():
    assert identify_clip_cause(ledger(),{},1.)['el_clipping_kwh']==1.

def test_no_clipping_when_actual_exceeds_request():
    assert identify_clip_cause(ledger(3.,2.),{},1.)['el_clipping_kwh']==0.

def test_half_hour_energy_units():
    assert identify_clip_cause(ledger(2.,3.),{},.5)['el_clipping_kwh']==.5

def test_scenario_matrix_is_prespecified():
    assert SELECTED==('load_plus_5pct','pv_minus_5pct') and len(POLICIES)==2

def test_reject_unfrozen_margin():
    with pytest.raises(ValueError,match='freezes'):
        audit(margin_kw=.01)


def test_battery_fields_use_actual_simulator_ledger_schema():
    row = ledger()
    row['p_bat_dis_kw'] = 1.25
    row['p_bat_ch_kw'] = 0.75
    result = identify_clip_cause(row, {}, 1.)
    assert result['p_dis_kw'] == 1.25
    assert result['p_ch_kw'] == 0.75
