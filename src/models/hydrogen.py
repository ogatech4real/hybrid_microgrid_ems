"""Hydrogen inventory utilities; conservation is enforced by the simulator."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class HydrogenParams:
    lhv_kwh_per_kg: float
    tank_kg: float


@dataclass
class HydrogenState:
    m_kg: float


def clamp(m_kg: float, prm: HydrogenParams) -> float:
    """Historical helper (do not use to conceal infeasible flow calculations)."""
    return max(0.0, min(prm.tank_kg, m_kg))
