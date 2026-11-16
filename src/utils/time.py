from __future__ import annotations
import pandas as pd

def ensure_datetime_index(df: pd.DataFrame, time_col: str, tz: str) -> pd.DataFrame:
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col], utc=False)
    if out[time_col].dt.tz is None:
        out[time_col] = out[time_col].dt.tz_localize(tz)
    else:
        out[time_col] = out[time_col].dt.tz_convert(tz)
    return out.set_index(time_col).sort_index()

def resample_power(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    return df.resample(freq).mean()
