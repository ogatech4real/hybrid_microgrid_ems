"""Gate 3E: separate electricity and hydrogen inventories, no arbitrary diesel equivalence.

Hydrogen LHV (chemical kWh) and reversible output at fuel-cell efficiency are
reported side by side, but never added to battery energy as if interchangeable.
"""
from __future__ import annotations
import math


def joint_inventory(initial, final, prm, *, soc_tolerance=0.01, h2_tolerance_kg=1.0):
    if not (0 <= soc_tolerance <= 1) or h2_tolerance_kg < 0:
        raise ValueError('Invalid terminal tolerances')
    capacity = prm.battery.e_kwh
    b0 = float(initial.battery.soc * capacity)
    b1 = float(final.battery.soc * capacity)
    h0 = float(initial.h2.m_kg)
    h1 = float(final.h2.m_kg)
    if not all(math.isfinite(x) for x in (b0,b1,h0,h1)):
        raise ValueError('Nonfinite storage inventory')
    battery_delta = b1-b0
    h_delta = h1-h0
    bmatch = abs(battery_delta)<=soc_tolerance*capacity+1e-8
    hmatch = abs(h_delta)<=h2_tolerance_kg+1e-8
    lhv = float(prm.hydrogen.lhv_kwh_per_kg)
    fc_eta = float(prm.fuelcell.eta)
    return {
      'initial_battery_kwh':b0,'final_battery_kwh':b1,
      'battery_delta_kwh':battery_delta,
      'initial_hydrogen_kg':h0,'final_hydrogen_kg':h1,
      'hydrogen_delta_kg':h_delta,
      'hydrogen_delta_chemical_lhv_kwh':h_delta*lhv,
      'hydrogen_delta_max_fc_electric_kwh':h_delta*lhv*fc_eta,
      'battery_end_matched':bool(bmatch),'hydrogen_end_matched':bool(hmatch),
      'joint_terminal_matched':bool(bmatch and hmatch),
      'claim_policy':'Separate inventories; chemical energy and battery electricity are not substituted; unvalidated diesel coefficients.'
    }


def diagnose_relaxation(forecast_failed: bool, oracle_success: bool|None):
    if not forecast_failed: return 'hard_target_solved'
    if oracle_success is True:return 'forecast_model_or_trajectory_sensitive_not_proven'
    if oracle_success is False:return 'both_forecast_and_oracle_failed_cannot_prove_physical_infeasibility'
    return 'unclassified_hard_solve_failure_oracle_not_run'
