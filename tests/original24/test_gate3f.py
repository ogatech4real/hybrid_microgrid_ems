"""Gate 3F regression: transparent archived case, no seasonal resets."""
from pathlib import Path
import csv
import json
import pytest
from src.experiments.gate3f_continuous import run
from src.experiments.gate3f_forensics import reconstruct, run as forensics
from src.experiments.gate3b_predictive import build_case


APRIL_TRACE = Path(__file__).resolve().parents[2] / "data/verification/gate3e_april_milp_trace.csv"


def test_april_trace_reproduces_exact_physical_state():
    rows=list(csv.DictReader(APRIL_TRACE.open(newline='',encoding='utf8')))
    assert len(rows)==72
    prm,state=reconstruct(rows[:71])
    assert abs(state.battery.soc-0.2942817)<0.002
    assert abs(state.h2.m_kg)<1e-6


def test_forensic_ablation_identifies_battery_floor(tmp_path):
    report=forensics(output=tmp_path, input_csv=APRIL_TRACE)
    results={x['trial']:x['success'] for x in report['isolated_solver_trials']}
    assert not results['full_joint_band']
    assert not results['soc_floor_only']
    assert results['soc_ceiling_only']
    assert results['hydrogen_band_only']
    assert results['no_terminal_bounds']
    assert not report['simple_power_bound_proves_unreachable']
    assert (tmp_path/'april_diagnosis.json').exists()


def test_continuous_retains_state_between_chunks(tmp_path):
    report=run(hours=4,chunk_hours=2,horizon=3,controllers=('rule_based',),out=tmp_path)
    summaries=list(csv.DictReader((tmp_path/'chunk_diagnostic_summary.csv').open()))
    assert len(summaries)==2
    assert abs(float(summaries[0]['final_battery_soc'])-float(summaries[1]['starting_battery_soc']))<1e-10
    assert abs(float(summaries[0]['final_hydrogen_kg'])-float(summaries[1]['starting_hydrogen_kg']))<1e-10
    assert report['no_storage_resets_between_chunks']
    assert report['strict_fuel_savings_claim_admissible'] is False


def test_continuous_chunk_boundary_invariance_rule_based(tmp_path):
    a=run(hours=6,chunk_hours=2,controllers=('rule_based',),out=tmp_path/'a')
    b=run(hours=6,chunk_hours=6,controllers=('rule_based',),out=tmp_path/'b')
    assert a['runs'][0]['fuel_l_generic_NOT_VALIDATED']==pytest.approx(b['runs'][0]['fuel_l_generic_NOT_VALIDATED'])
    assert a['runs'][0]['joint_final_battery_kwh']==pytest.approx(b['runs'][0]['joint_final_battery_kwh'])
    assert a['runs'][0]['joint_final_hydrogen_kg']==pytest.approx(b['runs'][0]['joint_final_hydrogen_kg'])


def test_continuous_rejects_window_overrun(tmp_path):
    with pytest.raises(ValueError):run(offset=8750,hours=12,out=tmp_path)


def test_forensics_rejects_ambiguous_sources(tmp_path):
    with pytest.raises(ValueError):forensics(input_zip='unused.zip',input_csv='unused.csv',output=tmp_path)
