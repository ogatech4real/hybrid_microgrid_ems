"""Independent physical invariants and boundary-case regression tests for Gate 1.

This is a supervisory, interval-average *energy* model, not an EMT model.
"""
from __future__ import annotations

from dataclasses import replace
import math
import random
from pathlib import Path

import pytest

from src.experiments.common import build
from src.utils.config import load_config
from src.models import battery, electrolyzer, fuelcell, hydrogen, diesel
from src.sim.microgrid_simulator import step


@pytest.fixture
def plant():
    prm, state = build(load_config(Path(__file__).resolve().parents[2] / "configs/paper.yaml"))
    return prm, state


def action(**kwargs):
    ans = dict(p_bat_ch_kw=0, p_bat_dis_kw=0, p_el_kw=0, p_fc_kw=0,
               p_dg_kw=0, u_el=0, u_fc=0, u_dg=0)
    ans.update(kwargs)
    return ans


def assert_ledger(st, next_st, ledger, prm, initial_load, initial_pv):
    """Check conservation independently of the simulator's residual field."""
    dt = prm.dt_h
    assert ledger['load_kw'] == pytest.approx(initial_load)
    assert ledger['pv_kw'] == pytest.approx(initial_pv)
    assert 0 <= ledger['p_pv_curt_kw'] <= initial_pv + 1e-7
    assert ledger['p_pv_used_kw'] + ledger['p_pv_curt_kw'] == pytest.approx(initial_pv, abs=1e-7)
    assert ledger['p_pv_curt_kw'] >= -1e-7
    assert ledger['p_dump_kw'] >= -1e-7
    assert 0 <= ledger['p_unserved_kw'] <= initial_load + 1e-7
    assert ledger['p_served_kw'] == pytest.approx(initial_load - ledger['p_unserved_kw'], abs=1e-7)
    assert ledger['p_served_kw'] >= -1e-7
    assert not (ledger['p_bat_ch_kw'] > 1e-8 and ledger['p_bat_dis_kw'] > 1e-8)
    assert not (ledger['u_el'] and ledger['u_fc'])
    lhs = (ledger['p_pv_used_kw'] + ledger['p_dg_kw'] + ledger['p_fc_kw'] +
           ledger['p_bat_dis_kw'] + ledger['p_unserved_kw'])
    rhs = (initial_load + ledger['p_bat_ch_kw'] + ledger['p_el_kw'] +
           ledger['p_comp_kw'] + ledger['p_dump_kw'])
    assert lhs == pytest.approx(rhs, abs=1e-6)
    dsoc = (prm.battery.eta_ch * ledger['p_bat_ch_kw'] -
            ledger['p_bat_dis_kw'] / prm.battery.eta_dis) * dt / prm.battery.e_kwh
    assert next_st.battery.soc - st.battery.soc == pytest.approx(dsoc, abs=1e-8)
    assert prm.battery.soc_min - 1e-8 <= next_st.battery.soc <= prm.battery.soc_max + 1e-8
    assert next_st.h2.m_kg - st.h2.m_kg == pytest.approx(
        ledger['h2_produced_kg'] - ledger['h2_consumed_kg'], abs=1e-8)
    assert 0 - 1e-8 <= next_st.h2.m_kg <= prm.hydrogen.tank_kg + 1e-8
    assert ledger['p_fc_kw'] == pytest.approx(ledger['h2_consumed_kg'] * prm.fuelcell.eta * prm.hydrogen.lhv_kwh_per_kg / dt)
    assert ledger['h2_produced_kg'] == pytest.approx(ledger['p_el_kw'] * prm.electrolyzer.eta * dt / prm.hydrogen.lhv_kwh_per_kg)
    assert ledger['diesel_fuel_l'] == pytest.approx(diesel.fuel_liters(dt, ledger['p_dg_kw'], int(ledger['u_dg']), prm.diesel))
    if next_st.dg.u_on:
        assert prm.diesel.p_kw_min - 1e-8 <= ledger['p_dg_kw'] <= prm.diesel.p_kw_max + 1e-8
    else:
        assert ledger['p_dg_kw'] == 0
    for p, u, lo, hi in (
        (ledger['p_el_kw'], ledger['u_el'], prm.electrolyzer.p_kw_min, prm.electrolyzer.p_kw_max),
        (ledger['p_fc_kw'], ledger['u_fc'], prm.fuelcell.p_kw_min, prm.fuelcell.p_kw_max),
    ):
        if u:
            assert lo - 1e-7 <= p <= hi + 1e-7
        else:
            assert p == 0


def test_nominal_zero_action_and_unserved(plant):
    prm, st = plant
    nxt, led = step(st, 12, 3, action(), prm)
    assert led['p_unserved_kw'] == pytest.approx(9)
    assert_ledger(st, nxt, led, prm, 12, 3)


def test_battery_at_floor_does_not_create_energy(plant):
    prm, st = plant
    st.battery.soc = prm.battery.soc_min
    nxt, led = step(st, 120, 0, action(p_bat_dis_kw=120), prm)
    assert led['p_bat_dis_kw'] == 0
    assert led['p_unserved_kw'] == 120
    assert_ledger(st, nxt, led, prm, 120, 0)


def test_battery_at_ceiling_does_not_charge(plant):
    prm, st = plant
    st.battery.soc = prm.battery.soc_max
    nxt, led = step(st, 0, 60, action(p_bat_ch_kw=60), prm)
    assert led['p_bat_ch_kw'] == 0
    assert led['p_pv_curt_kw'] == 60
    assert_ledger(st, nxt, led, prm, 0, 60)


def test_battery_energy_binds_before_rating(plant):
    prm, st = plant
    st.battery.soc = prm.battery.soc_min + 0.001
    nxt, led = step(st, 100, 0, action(p_bat_dis_kw=100), prm)
    assert led['p_bat_dis_kw'] == pytest.approx(0.001 * prm.battery.e_kwh * prm.battery.eta_dis / prm.dt_h)
    assert_ledger(st, nxt, led, prm, 100, 0)


def test_empty_hydrogen_cannot_run_fc(plant):
    prm, st = plant
    st.h2.m_kg = 0.0
    nxt, led = step(st, 50, 0, action(p_fc_kw=60, u_fc=1), prm)
    assert led['p_fc_kw'] == 0
    assert led['h2_consumed_kg'] == 0
    assert_ledger(st, nxt, led, prm, 50, 0)


def test_hydrogen_inventory_limits_fc_output(plant):
    prm, st = plant
    st.h2.m_kg = 0.3
    nxt, led = step(st, 40, 0, action(p_fc_kw=60, u_fc=1), prm)
    expected = st.h2.m_kg * prm.fuelcell.eta * prm.hydrogen.lhv_kwh_per_kg / prm.dt_h
    assert led['p_fc_kw'] == pytest.approx(expected)
    assert nxt.h2.m_kg == pytest.approx(0, abs=1e-8)
    assert_ledger(st, nxt, led, prm, 40, 0)


def test_full_hydrogen_cannot_run_el(plant):
    prm, st = plant
    st.h2.m_kg = prm.hydrogen.tank_kg
    nxt, led = step(st, 0, 120, action(p_el_kw=80, u_el=1), prm)
    assert led['p_el_kw'] == 0
    assert led['p_comp_kw'] == 0
    assert nxt.h2.m_kg == st.h2.m_kg
    assert_ledger(st, nxt, led, prm, 0, 120)


def test_hydrogen_tank_capacity_limits_el_output(plant):
    prm, st = plant
    st.h2.m_kg = prm.hydrogen.tank_kg - 0.2
    nxt, led = step(st, 0, 100, action(p_el_kw=80, u_el=1), prm)
    expected = .2 * prm.hydrogen.lhv_kwh_per_kg / (prm.electrolyzer.eta * prm.dt_h)
    assert led['p_el_kw'] == pytest.approx(expected)
    assert nxt.h2.m_kg == pytest.approx(prm.hydrogen.tank_kg)
    assert_ledger(st, nxt, led, prm, 0, 100)


def test_insufficient_supply_turns_off_optional_electrolysis(plant):
    prm, st = plant
    nxt, led = step(st, 20, 0, action(p_el_kw=80, u_el=1, p_bat_ch_kw=50), prm)
    assert led['p_el_kw'] == 0
    assert led['p_comp_kw'] == 0
    assert led['p_bat_ch_kw'] == 0
    assert led['p_unserved_kw'] == 20
    assert_ledger(st, nxt, led, prm, 20, 0)


def test_priority_load_before_electrolyser_even_if_minload(plant):
    prm, st = plant
    # Mandatory electrical demand is served ahead of optional converter load.
    nxt, led = step(st, 20, 25, action(p_el_kw=30, u_el=1), prm)
    assert led['p_el_kw'] == 0
    assert led['p_unserved_kw'] == 0
    assert led['p_pv_curt_kw'] == pytest.approx(5)
    assert_ledger(st, nxt, led, prm, 20, 25)


def test_no_pv_means_no_pv_curtailment_even_with_diesel_overproduction(plant):
    prm, st = plant
    nxt, led = step(st, 0, 0, action(p_dg_kw=100, u_dg=1), prm)
    assert led['p_pv_curt_kw'] == 0
    assert led['p_dump_kw'] == 100
    assert_ledger(st, nxt, led, prm, 0, 0)


def test_pv_curtailment_and_nonrenewable_dump_are_separate(plant):
    prm, st = plant
    nxt, led = step(st, 0, 10, action(p_dg_kw=100, u_dg=1), prm)
    assert led['p_pv_curt_kw'] == 10
    assert led['p_dump_kw'] == 100
    assert_ledger(st, nxt, led, prm, 0, 10)


def test_diesel_commitment_min_up_down(plant):
    prm, st = plant
    nxt, led = step(st, 20, 0, action(p_dg_kw=40, u_dg=1), prm)
    assert led['u_dg'] == 1
    nxt2, led2 = step(nxt, 20, 0, action(), prm)
    assert led2['u_dg'] == 1
    nxt3, led3 = step(nxt2, 20, 0, action(), prm)
    assert led3['u_dg'] == 0
    nxt4, led4 = step(nxt3, 20, 0, action(p_dg_kw=40, u_dg=1), prm)
    assert led4['u_dg'] == 0
    nxt5, led5 = step(nxt4, 20, 0, action(p_dg_kw=40, u_dg=1), prm)
    assert led5['u_dg'] == 1
    for s, s2, l in [(st,nxt,led),(nxt,nxt2,led2),(nxt2,nxt3,led3),(nxt3,nxt4,led4),(nxt4,nxt5,led5)]:
        assert_ledger(s,s2,l,prm,20,0)


def test_ramp_limit_on_running_converter(plant):
    prm, st = plant
    st.fc = fuelcell.FuelCellState(1, 20)
    nxt, led = step(st, 35, 0, action(p_fc_kw=60, u_fc=1), prm)
    assert led['p_fc_kw'] == 40
    assert_ledger(st,nxt,led,prm,35,0)


def test_battery_direct_step_rejects_infeasible_command(plant):
    prm, st = plant
    with pytest.raises(ValueError):
        battery.step(st.battery, 100, 100, prm.dt_h, prm.battery)
    with pytest.raises(ValueError):
        battery.step(battery.BatteryState(prm.battery.soc_min), 0, 1, prm.dt_h, prm.battery)


@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), -1.0])
def test_bad_inputs_are_rejected(plant, invalid):
    prm, st = plant
    with pytest.raises(ValueError):
        step(st, invalid, 0, action(), prm)
    with pytest.raises(ValueError):
        step(st, 0, 0, action(p_dg_kw=invalid), prm)


def test_randomised_multistep_conservation(plant):
    prm, st = plant
    rng = random.Random(7451)
    for i in range(800):
        load = rng.uniform(0, 240)
        pv = rng.uniform(0, 160) if i % 2 == 0 else 0
        a = action(p_bat_ch_kw=rng.uniform(0,150), p_bat_dis_kw=rng.uniform(0,150),
                   p_el_kw=rng.uniform(0,100),p_fc_kw=rng.uniform(0,70),p_dg_kw=rng.uniform(0,220),
                   u_el=rng.randrange(2),u_fc=rng.randrange(2),u_dg=rng.randrange(2))
        nxt, led = step(st, load, pv, a, prm)
        assert_ledger(st,nxt,led,prm,load,pv)
        st = nxt


def test_ledger_is_compatible_with_kpis(plant):
    import pandas as pd
    from src.sim import kpis
    prm, st = plant
    nxt, led = step(st, 30, 70, action(p_bat_ch_kw=40), prm)
    df = pd.DataFrame([led])
    assert kpis.curtailment_kwh(df, prm.dt_h) == pytest.approx(0)
    assert kpis.battery_efc(df, prm.dt_h, prm.battery.e_kwh) == pytest.approx(40*prm.dt_h/(2*prm.battery.e_kwh))
    assert kpis.dump_energy_kwh(df, prm.dt_h) == 0


def test_absent_diesel_is_forced_off(plant):
    prm, st = plant
    prm.diesel = replace(prm.diesel, p_kw_max=0, p_kw_min=0)
    nxt, led = step(st, 40, 0, action(u_dg=1, p_dg_kw=100), prm)
    assert led['u_dg'] == 0
    assert led['p_dg_kw'] == 0
    assert led['diesel_fuel_l'] == 0
    assert_ledger(st, nxt, led, prm, 40, 0)


def test_absent_hydrogen_conversion_hardware(plant):
    prm, st = plant
    prm.hydrogen = replace(prm.hydrogen, tank_kg=0)
    st.h2.m_kg = 0
    prm.electrolyzer = replace(prm.electrolyzer, p_kw_min=0, p_kw_max=0)
    prm.fuelcell = replace(prm.fuelcell, p_kw_min=0, p_kw_max=0)
    nxt, led = step(st, 10, 30, action(u_el=1, p_el_kw=60, u_fc=1, p_fc_kw=40), prm)
    assert led['p_el_kw'] == led['p_fc_kw'] == 0
    assert led['p_pv_curt_kw'] == 20
    assert_ledger(st, nxt, led, prm, 10, 30)


def test_no_optional_load_when_community_unserved(plant):
    prm, st = plant
    nxt, led = step(st, 70, 25, action(p_bat_ch_kw=80, p_el_kw=60, u_el=1), prm)
    assert led['p_unserved_kw'] > 0
    assert led['p_bat_ch_kw'] == 0
    assert led['p_el_kw'] == 0
    assert_ledger(st, nxt, led, prm, 70, 25)
