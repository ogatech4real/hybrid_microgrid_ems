import pytest
from src.experiments.gate3gc_comparison import evaluate_endpoint, screen_pairs, target_band
from src.experiments.gate3b_predictive import build_case


def _summary(controller='rule_based', soc=.5,h2=0.,fuel=10.,unserved=0.):
    return dict(controller=controller,final_battery_soc=soc,battery_capacity_kwh=400.,
                final_hydrogen_kg=h2, engineering_unserved_kwh=unserved,
                fallback_count=0,hard_terminal_relaxations=0,
                fuel_l_generic_NOT_VALIDATED=fuel)


def test_nominal_target_passes():
    prm,_=build_case('P4')
    b=target_band(prm,.5,0.)
    assert evaluate_endpoint(_summary(),b)['joint_target_met']


def test_hydrogen_absence_fails_two_kg():
    prm,_=build_case('P4')
    assert not evaluate_endpoint(_summary(),target_band(prm,.5,2.))['joint_target_met']


def test_two_matching_controllers_screen_but_no_validated_savings():
    prm,_=build_case('P4'); b=target_band(prm,.5,0.)
    a=evaluate_endpoint(_summary(),b)
    c=evaluate_endpoint(_summary('milp_causal',fuel=8.),b)
    r=screen_pairs([a,c])[0]
    assert r['generic_comparison_screen_pass']
    assert not r['validated_fuel_savings_claim_admissible']


def test_endpoint_match_not_enough_when_load_shedding_differs():
    prm,_=build_case('P4'); b=target_band(prm,.5,0.)
    r=screen_pairs([evaluate_endpoint(_summary(),b),evaluate_endpoint(_summary('milp_causal',unserved=2.),b)])[0]
    assert not r['generic_comparison_screen_pass']


def test_invalid_target_rejected():
    prm,_=build_case('P4')
    with pytest.raises(ValueError): target_band(prm,1.4,0.)
