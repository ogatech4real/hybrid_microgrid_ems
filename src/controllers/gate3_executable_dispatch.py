"""Phase T opt-in executable-command adapter. NOT installed into production call path.

Wraps existing two-stage MILP with current-H2 first-step fuel-cell guard, then
boundedly cleans only OFF-state electrolyser residuals. Reuses the established
Phase O guard; has no dependency on the Phase R experiment driver.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from src.controllers import milp_deterministic as milp
from src.experiments.gate3_closure_phase_o import shadow_fc_min_guard, available_fc_kw

EL_OFF_LIMIT_KW = 1e-5

class DispatchCertificationError(ArithmeticError):
    pass

@dataclass(frozen=True)
class Certification:
    fc_guard_applied: bool
    available_fc_kw: float
    cleaned_el_off_kw: float
    solver_status: str


def optimize_executable(state, forecast_load_kw, forecast_pv_kw, prm, *, time_limit_s=12., _optimizer=None, **constraints):
    """Return (unmodified solver solution except bounded command normalization, certificate).

    Caller MUST still execute the unchanged plant, reconcile state and energy,
    and check hard terminal and reliability requirements. This is not a
    feasibility guarantee; solver primal remains unchanged.
    """
    counters={'rows_added':0}
    cap=available_fc_kw(state, prm)
    if not isfinite(cap) or cap<0:
        raise DispatchCertificationError('Invalid current fuel-cell hydrogen power capacity')
    with shadow_fc_min_guard(state,prm,counters):
        solution=(_optimizer or milp.optimize)(state,forecast_load_kw,forecast_pv_kw,prm,
                               time_limit_s=time_limit_s,**constraints)
    if solution.status!='optimal':
        raise DispatchCertificationError('MILP returned nonoptimal dispatch')
    action=solution.action
    ue=action['u_el']; power=float(action['p_el_kw'])
    if ue not in (0,1) or not isfinite(power) or power<0:
        raise DispatchCertificationError('Invalid electrolyser commitment or power')
    removed=0.
    if ue==0 and power!=0.:
        if power>EL_OFF_LIMIT_KW:
            raise DispatchCertificationError('OFF-state electrolyser residual exceeds frozen bound')
        removed=power
        action['p_el_kw']=0.
    uf=action['u_fc']; pfc=float(action['p_fc_kw'])
    if uf not in (0,1) or not isfinite(pfc) or pfc<0:
        raise DispatchCertificationError('Invalid fuel-cell commitment or power')
    if uf==1 and cap < prm.fuelcell.p_kw_min:
        raise DispatchCertificationError('Non-executable fuel-cell commitment')
    if uf==0 and pfc>EL_OFF_LIMIT_KW:
        raise DispatchCertificationError('OFF-state fuel-cell power inconsistent with commitment')
    return solution,Certification(bool(counters['rows_added']),cap,removed,solution.status)
