"""Explicit UK-DALE 1 Hz mains data reader. This does NOT rebuild the archived CSV."""
from __future__ import annotations
import pandas as pd

UKDALE_MAINS_COLUMNS = ("timestamp", "active_power_w", "apparent_power_va", "rms_voltage_v")

def read_mains_active_power(path, *, freq="30min", minimum_coverage=0.95):
    """Read active power only; reject incomplete intervals rather than inventing demand.

    For regular 1 Hz records, an interval must have at least minimum_coverage of
    its expected samples. Duplicate timestamps are rejected; UTC is mandatory.
    """
    if not (0 < minimum_coverage <= 1):
        raise ValueError("minimum_coverage must lie in (0, 1]")
    df = pd.read_csv(path, sep=r"\s+", header=None, names=list(UKDALE_MAINS_COLUMNS))
    if df.empty:
        raise ValueError("Empty UK-DALE file")
    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps")
    ts = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    s = pd.Series(df["active_power_w"].astype(float).to_numpy() / 1000.0, index=ts, name="load_kw").sort_index()
    if s.isna().any() or (s < 0).any():
        raise ValueError("Invalid measured active power")
    step = pd.Timedelta(freq)
    required_count = step.total_seconds() * minimum_coverage  # mains.dat is 1 Hz
    counts = s.resample(freq).count()
    means = s.resample(freq).mean()
    means[counts < required_count] = float("nan")
    return means.rename("load_kw")


def aggregate_community(house_series, *, feeder_multiplier=1.0):
    """Aggregate measured houses at common timestamps; multiplier is explicit.

    This forms a synthetic feeder, not a validated remote-community demand trace.
    """
    if not house_series or feeder_multiplier <= 0:
        raise ValueError("Need houses and a positive feeder multiplier")
    frame = pd.concat(house_series, axis=1, join="inner").dropna()
    if frame.empty:
        raise ValueError("No overlapping complete household measurements")
    return (frame.sum(axis=1) * feeder_multiplier).rename("community_load_kw")
