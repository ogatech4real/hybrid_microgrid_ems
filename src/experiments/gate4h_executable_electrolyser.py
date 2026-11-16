"""Gate 4H research-only first-hour EL executable-feasibility reoptimisation.

The existing MILP, plant and safety thresholds remain frozen. The candidate is
used solely through the Gate 4F opt-in experiment's _optimizer injection point.
"""
from __future__ import annotations
from contextlib import contextmanager
from unittest.mock import patch
from src.controllers import milp_deterministic as milp
from src.sim.microgrid_simulator import step


@contextmanager
def first_hour_el_off():
    """Insert ue[0]=0 into the primary MILP; preserve any outer FC guard."""
    previous = milp._LP.solve
    def solve(self, objective, time_limit):
        if not getattr(self, '_gate4h_el_row', False):
            self.row({self.names.index('ue[0]'): 1.0}, lo=0.0, hi=0.0)
            self._gate4h_el_row = True
        return previous(self, objective, time_limit)
    with patch.object(milp._LP, 'solve', solve):
        yield


def electrolyser_rejected_on_forecast(solution, state, loads, pvs, prm):
    """Check unchanged plant at forecast inputs, not the future actual inputs."""
    if int(solution.action['u_el']) != 1:
        return False
    _, ledger = step(state, float(loads[0]), float(pvs[0]), solution.action, prm)
    return float(ledger['p_el_kw']) < float(prm.electrolyzer.p_kw_min) - 1e-8


def make_optimizer(state, forecast_loads, forecast_pvs, prm, counters=None):
    """Return an optimizer injectable into both fixed and adaptive solvers.

    On a predicted first-hour EL rejection, resolve the same MILP with EL OFF.
    This does not post-hoc edit an action or relax reliability/reserve rows.
    """
    def optimize(*args, **kwargs):
        solution = milp.optimize(*args, **kwargs)
        if solution.status != 'optimal':
            return solution
        if not electrolyser_rejected_on_forecast(solution, state, forecast_loads, forecast_pvs, prm):
            return solution
        if counters is not None:
            counters['el_reoptimization_attempts'] = counters.get('el_reoptimization_attempts', 0) + 1
        with first_hour_el_off():
            candidate = milp.optimize(*args, **kwargs)
        if candidate.status != 'optimal' or int(candidate.action['u_el']) != 0:
            raise ArithmeticError('First-hour electrolyser OFF reoptimisation failed')
        if counters is not None:
            counters['el_reoptimizations'] = counters.get('el_reoptimizations', 0) + 1
        return candidate
    return optimize
