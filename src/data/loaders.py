from __future__ import annotations
import pandas as pd
from typing import Optional
from ..utils.time import ensure_datetime_index, resample_power


def _coerce_kw(s: pd.Series) -> pd.Series:
    s = s.astype(float)

    # Heuristic sanity check:
    # If median load is > 50, it is almost certainly still in watts, not kW,
    # for a UK-DALE-derived community of only a few houses.
    med = float(s.median())
    q95 = float(s.quantile(0.95))

    if med > 50 or q95 > 100:
        s = s / 1000.0

    return s


def load_load_csv(path: str, time_col: str, power_col_kw: str, tz: str, freq: str, scale: float = 1.0) -> pd.Series:
    df = pd.read_csv(path)
    df = ensure_datetime_index(df, time_col=time_col, tz=tz)

    s = df[power_col_kw].astype(float)
    s = _coerce_kw(s)

    s = s.rename("load_kw")
    s = resample_power(s.to_frame(), freq)["load_kw"]

    s = (scale * s).rename("load_kw")

    return s


def load_meteo_csv(path: str, time_col: str, ghi_col: str, temp_air_col: str, tz: str, freq: str,
                   wind_speed_col: Optional[str] = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = ensure_datetime_index(df, time_col=time_col, tz=tz)

    out = pd.DataFrame(index=df.index)
    out["ghi"] = df[ghi_col].astype(float)
    out["temp_air"] = df[temp_air_col].astype(float)

    if wind_speed_col and wind_speed_col in df.columns:
        out["wind_speed"] = df[wind_speed_col].astype(float)

    out = resample_power(out, freq)

    return out