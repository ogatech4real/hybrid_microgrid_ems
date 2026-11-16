"""G4-B: opt-in causal reserve policy; unchanged Gate 3 adapter and plant.

Research candidate only. The caller must record a one-hour-ahead prediction
BEFORE that hour is observed, then record the observation AFTER its completion.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from math import isfinite
from src.controllers.gate3_executable_dispatch import optimize_executable

MAX_RESERVE_KG = 2.0
SATURATION_RATIO = 0.10
HISTORY_HOURS = 24
MIN_HISTORY = 6
SHED_IMPROVEMENT_KW = 1e-7


@dataclass(frozen=True)
class ReserveDecision:
    forecast_error_ratio: float
    requested_reserve_kg: float
    enforced_h2_floor_kg: float
    emergency_checked: bool
    emergency_released: bool
    predicted_shed_normal_kw: float
    predicted_shed_selected_kw: float


class CausalReserveHistory:
    def __init__(self):
        self._errors = deque(maxlen=HISTORY_HOURS)
        self._loads = deque(maxlen=HISTORY_HOURS)

    def observe_completed_hour(self, *, predicted_net_load_kw, actual_load_kw, actual_pv_kw):
        values = (predicted_net_load_kw, actual_load_kw, actual_pv_kw)
        if not all(isfinite(float(v)) and float(v) >= 0 for v in values[1:]):
            raise ValueError('Invalid completed-hour observation')
        if not isfinite(float(predicted_net_load_kw)):
            raise ValueError('Invalid prior net-load forecast')
        self._errors.append(abs((float(actual_load_kw)-float(actual_pv_kw))-float(predicted_net_load_kw)))
        self._loads.append(float(actual_load_kw))

    @property
    def count(self):
        return len(self._errors)

    @property
    def error_ratio(self):
        if self.count < MIN_HISTORY:
            return 0.0
        return (sum(self._errors)/self.count)/max(sum(self._loads)/self.count, 1.0)

    @property
    def reserve_kg(self):
        return MAX_RESERVE_KG * min(1.0, max(0.0, self.error_ratio/SATURATION_RATIO))


def _first_hour_shed(solution):
    plan = getattr(solution, 'planned', None)
    if not plan or 'predicted_unserved_kw' not in plan[0]:
        raise ValueError('Missing first-hour predicted unserved power')
    value = float(plan[0]['predicted_unserved_kw'])
    if not isfinite(value) or value < 0:
        raise ValueError('Invalid first-hour predicted unserved power')
    return value


def optimize_adaptive_executable(state, forecast_load_kw, forecast_pv_kw, prm, *,
                                 history, safety_h2_floor_kg=0.0,
                                 _optimizer=None, time_limit_s=12.0, **constraints):
    """Return (MILPResult, Gate3Certification, ReserveDecision).

    The emergency candidate relaxes ONLY the adaptive reserve floor, never the
    independent safety floor. Does not touch actual plant hydrogen or SOC.
    """
    if not isinstance(history, CausalReserveHistory):
        raise TypeError('history must be causal completed-hour history')
    safety = float(safety_h2_floor_kg)
    if not isfinite(safety) or not (0 <= safety <= prm.hydrogen.tank_kg):
        raise ValueError('Invalid independent safety hydrogen floor')
    if 'hard_terminal_h2_floor_kg' in constraints or 'terminal_h2_target_kg' in constraints:
        raise ValueError('Hydrogen terminal requirement must be supplied only through declared reserve policy')
    requested = history.reserve_kg
    enforced = max(safety, requested)
    common = dict(constraints, time_limit_s=time_limit_s, hard_terminal_h2_floor_kg=enforced)
    if _optimizer is not None:
        common['_optimizer'] = _optimizer
    normal, certificate = optimize_executable(state, forecast_load_kw, forecast_pv_kw, prm, **common)
    shed_normal = _first_hour_shed(normal)
    checked = False
    released = False
    selected_shed = shed_normal
    if shed_normal > SHED_IMPROVEMENT_KW and enforced > safety:
        checked = True
        emergency_args = dict(common, hard_terminal_h2_floor_kg=safety)
        try:
            candidate, candidate_certificate = optimize_executable(
                state, forecast_load_kw, forecast_pv_kw, prm, **emergency_args)
            candidate_shed = _first_hour_shed(candidate)
            if candidate_shed + SHED_IMPROVEMENT_KW < shed_normal:
                normal, certificate = candidate, candidate_certificate
                selected_shed = candidate_shed
                released = True
        except (ArithmeticError, RuntimeError, ValueError):
            # Report the normal candidate's shedding; never claim a release.
            pass
    return normal, certificate, ReserveDecision(
        forecast_error_ratio=history.error_ratio, requested_reserve_kg=requested,
        enforced_h2_floor_kg=safety if released else enforced,
        emergency_checked=checked, emergency_released=released,
        predicted_shed_normal_kw=shed_normal, predicted_shed_selected_kw=selected_shed)
