from __future__ import annotations

import numpy as np
import pandas as pd


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        raise KeyError(f"Expected column '{name}' in simulator outputs. Available: {list(df.columns)}")
    return df[name]


def eens(out: pd.DataFrame, dt_h: float) -> float:
    """Expected Energy Not Served (kWh)."""
    return float((_col(out, "p_unserved_kw").astype(float) * float(dt_h)).sum())


def lolp(out: pd.DataFrame) -> float:
    """Loss of Load Probability (fraction of steps with any unserved load)."""
    unserved = _col(out, "p_unserved_kw").astype(float)
    if len(unserved) == 0:
        return 0.0
    return float((unserved > 1e-9).mean())


def diesel_runtime(out: pd.DataFrame, dt_h: float) -> float:
    """Diesel runtime (hours)."""
    if "u_dg" in out.columns:
        u = _col(out, "u_dg").astype(float)
    else:
        u = (_col(out, "p_dg_kw").astype(float) > 1e-6).astype(float)
    return float((u * float(dt_h)).sum())


def battery_efc(out: pd.DataFrame, dt_h: float, e_kwh: float) -> float:
    """Battery equivalent full cycles from charge+discharge throughput/(2*capacity)."""
    if e_kwh <= 0:
        return 0.0
    pch = _col(out, "p_bat_ch_kw").astype(float).clip(lower=0.0)
    pdis = _col(out, "p_bat_dis_kw").astype(float).clip(lower=0.0)
    throughput = float(((pch + pdis) * float(dt_h)).sum())
    return float(throughput / (2.0 * float(e_kwh)))


def curtailment_kwh(out: pd.DataFrame, dt_h: float) -> float:
    """PV curtailment only (excludes diesel/other surplus)."""
    name = "p_pv_curt_kw" if "p_pv_curt_kw" in out else "p_curt_kw"
    return float((_col(out, name).astype(float) * float(dt_h)).sum())

def dump_energy_kwh(out: pd.DataFrame, dt_h: float) -> float:
    return float((_col(out, "p_dump_kw").astype(float) * float(dt_h)).sum())


def unserved_kwh(out: pd.DataFrame, dt_h: float) -> float:
    return float((_col(out, "p_unserved_kw").astype(float) * float(dt_h)).sum())
