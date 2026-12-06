"""Read-only data extraction for the fixed Stage 4 validation split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HY_FILE = Path("data/external/HY2RES_202404.csv")
NO_FILE = Path("data/external/Energy community 400 v3.xlsx")
METERS = tuple(f"E-U {i:03}" for i in (1, 2, 3, 4, 5, 6, 8, 9, 10, 12))
HOLDOUT = "2024-04-12"
HY_FIELDS = ("P_elec", "P_comp", "P_pur", "h2_total", "h2_flow", "pres_buf", "pres_comp")


def md5(path, expected):
    with path.open("rb") as file:
        value = hashlib.file_digest(file, "md5").hexdigest()
    if value != expected:
        raise ValueError(f"Published MD5 mismatch: {path}")
    return value


def interval_sums(data, seconds):
    return {
        "seconds": float(seconds.sum()),
        "flow_nl": float((data.h2_flow * seconds / 3600).sum()),
        "electrolyser_kwh": float((data.P_elec * seconds / 3_600_000).sum()),
        "compressor_kwh": float((data.P_comp * seconds / 3_600_000).sum()),
        "purifier_kwh": float((data.P_pur * seconds / 3_600_000).sum()),
        "compressor_duty_fraction": float(seconds[data.P_comp.gt(0)].sum() / seconds.sum()),
    }


def errors(rows, slope):
    measured = sum(row["flow_nl"] for row in rows)
    residuals = [slope * row["electrolyser_kwh"] - row["flow_nl"] for row in rows]
    return {"bins": len(rows), "measured_nl": measured, "predicted_nl": measured + sum(residuals),
            "mae_nl": sum(map(abs, residuals)) / len(rows),
            "normalized_mae": sum(map(abs, residuals)) / measured, "signed_bias": sum(residuals) / measured}


def hy2res():
    digest = md5(HY_FILE, "9a3c3e3b1668596854b43bfd790d3e0e")
    data = pd.read_csv(HY_FILE, sep=";")
    time = pd.to_datetime(data.datetime, errors="raise")
    elapsed = time.diff().dt.total_seconds()
    finite = pd.Series(np.isfinite(data[list(HY_FIELDS)].to_numpy()).all(axis=1), index=data.index)
    valid = finite & ~time.duplicated(keep=False) & data.Breaks.isna() & data.h2_flow.gt(0) & data.P_elec.gt(0)
    pair = valid & valid.shift(fill_value=False) & elapsed.between(1, 6) & data.h2_total.diff().ge(0)
    group = (~pair).cumsum()
    episodes, bins = [], []
    exclusions = {"candidate_production_runs_under_30_minutes": 0,
                  "trimmed_clock_bins_insufficient_coverage": 0, "trimmed_clock_bins_unsteady": 0}
    for _, episode in data.loc[pair].groupby(group[pair]):
        index = episode.index
        first, last = index[0] - 1, index[-1]
        start, end = time[first], time[last]
        sums = interval_sums(episode, elapsed[index])
        if sums["seconds"] < 1800:
            exclusions["candidate_production_runs_under_30_minutes"] += 1
            continue
        role = "holdout" if str(start.date()) == HOLDOUT else "development"
        if role == "development" and not start.date() < pd.Timestamp(HOLDOUT).date():
            raise ValueError("Post-holdout episode would violate temporal split")
        reg = float(data.h2_total[last] - data.h2_total[first])
        episode_id = f"episode_{len(episodes) + 1:02}"
        episodes.append(dict(id=episode_id, role=role, start=str(start), end=str(end),
                             csv_start_row=int(first + 2), csv_end_row=int(last + 2),
                             register_change_nl=reg, rate_register_relative_error=(sums["flow_nl"] - reg) / reg,
                             **sums))
        trimmed = index[(time[index] >= start + pd.Timedelta(minutes=5)) &
                        (time[index] < end - pd.Timedelta(minutes=5))]
        for label, block in data.loc[trimmed].groupby(time[trimmed].dt.floor("5min")):
            seconds = elapsed[block.index]
            if seconds.sum() < 294:
                exclusions["trimmed_clock_bins_insufficient_coverage"] += 1
                continue
            cv = block[["P_elec", "h2_flow"]].std(ddof=0) / block[["P_elec", "h2_flow"]].mean()
            if (cv > .1).any():
                exclusions["trimmed_clock_bins_unsteady"] += 1
                continue
            bins.append(dict(episode=episode_id, role=role, clock_bin=str(label),
                             electrolyser_mean_kw=float(block.P_elec.mean() / 1000),
                             buffer_mean_bar=float(block.pres_buf.mean()),
                             tank_mean_bar=float(block.pres_comp.mean()), **interval_sums(block, seconds)))

    development = [b for b in bins if b["role"] == "development"]
    holdout = [b for b in bins if b["role"] == "holdout"]
    if (len(episodes), len(development), len(holdout)) != (10, 355, 102):
        raise ValueError("Unexpected episode or bin counts relative to the approved design")
    powers = [b["electrolyser_mean_kw"] for b in development]
    lo, hi = min(powers), max(powers)
    support = [b for b in holdout if lo <= b["electrolyser_mean_kw"] <= hi]
    # Fit one coefficient on development bin integrals, with intercept fixed at zero.
    energy = np.array([b["electrolyser_kwh"] for b in development])
    volume = np.array([b["flow_nl"] for b in development])
    slope = float((energy @ volume) / (energy @ energy))
    rating = errors(support, slope)
    coverage = len(support) / len(holdout)
    requirements = {
        "normalized_mae_le_0_15": rating["normalized_mae"] <= .15,
        "absolute_bias_le_0_10": abs(rating["signed_bias"]) <= .10,
        "support_coverage_ge_0_80": coverage >= .80,
    }
    for b in bins:
        b["in_power_support"] = lo <= b["electrolyser_mean_kw"] <= hi
        b["predicted_nl"] = slope * b["electrolyser_kwh"]
        b["signed_error_nl"] = b["predicted_nl"] - b["flow_nl"]
    full = errors([e for e in episodes if e["role"] == "holdout"], slope)
    full["episodes"] = full.pop("bins")
    full["episode_absolute_nl_error"] = full.pop("mae_nl")
    envelopes = {}
    for role, selected in (("development", development), ("holdout", holdout)):
        envelopes[role] = {
            key: [min(b[key] for b in selected), max(b[key] for b in selected)]
            for key in ("electrolyser_mean_kw", "buffer_mean_bar", "tank_mean_bar", "compressor_duty_fraction")
        }
        envelopes[role]["compressor_active_bins"] = sum(b["compressor_duty_fraction"] > 0 for b in selected)
        envelopes[role]["compressor_kwh"] = sum(b["compressor_kwh"] for b in selected)
        envelopes[role]["purifier_kwh"] = sum(b["purifier_kwh"] for b in selected)
        envelopes[role]["observed_nl_per_kwh"] = (
            sum(b["flow_nl"] for b in selected) / sum(b["electrolyser_kwh"] for b in selected)
        )
    return dict(source=HY_FILE.as_posix(), source_md5=digest, model="through-origin OLS on development bin integrals",
                slope_nl_per_kwh=slope, thresholds="study-specific screening thresholds",
                holdout_date=HOLDOUT, in_support=rating, all_eligible_holdout=errors(holdout, slope),
                support_coverage=coverage, requirements=requirements, passed=all(requirements.values()),
                full_holdout_episode=full, envelopes=envelopes, exclusions=exclusions,
                episodes=episodes, bins=bins)


def norwegian_rows():
    import openpyxl

    digest = md5(NO_FILE, "8491f9ac848abce2def6409018bcdc06")
    workbook = openpyxl.load_workbook(NO_FILE, read_only=True, data_only=True)
    try:
        grid = list(workbook["Grid_limits"].values)
        names = sorted(header for header, sector in zip(grid[0], grid[3]) if sector == "Residential")[:10]
        if tuple(names) != METERS:
            raise ValueError("Residential selection does not match the approved meter IDs")
        rows = workbook["Load"].iter_rows(max_col=1 + max(grid[0].index(name) for name in names),
                                          max_row=6578, values_only=True)
        headers = next(rows)
        columns = [headers.index(name) for name in names]
        records = []
        for source_row, row in enumerate(rows, start=2):
            data = [row[c] for c in columns]
            if not all(isinstance(v, (float, int)) and np.isfinite(v) and v >= 0 for v in data):
                raise ValueError(f"Invalid selected load cell in row {source_row}")
            timestamp = pd.Timestamp(row[0])
            records.append(dict(workbook_row=source_row, raw_timestamp=str(timestamp),
                                aligned_hour=str(timestamp.round("h")), load_kw=sum(data)))
    finally:
        workbook.close()
    index = pd.to_datetime([r["aligned_hour"] for r in records])
    if not index.equals(pd.date_range("2024-01-01", "2024-10-01", freq="h")):
        raise ValueError("Unexpected aligned Load timestamps")
    boundary = records.pop()
    return digest, names, records, boundary


def norwegian():
    digest, names, records, boundary = norwegian_rows()
    selection = records[:48]
    day = [r["load_kw"] for r in selection[24:]]
    if not np.allclose((min(day), max(day), sum(day)), (42.516, 60.371, 1170.322), rtol=0, atol=1e-6):
        raise ValueError("January 2 native demand failed the approved intake anchors")
    for i, row in enumerate(selection):
        row["role"] = "dispatch" if i >= 24 else "history"
    return dict(source=NO_FILE.as_posix(), source_md5=digest, meter_ids=names, load_scale=1,
                aggregate_site_count=len(names), aligned_source_hours=len(records), excluded_boundary=boundary,
                dispatch_day="2024-01-02", minimum_kw=min(day), maximum_kw=max(day),
                demand_kwh=sum(day), hours=selection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("hy2res_validation.json", "norwegian_demand.json")):
        raise FileExistsError("Use a fresh extraction directory")
    for name, extract in (("hy2res_validation.json", hy2res), ("norwegian_demand.json", norwegian)):
        evidence = extract()
        with (out / name).open("x", encoding="utf-8") as file:
            json.dump(evidence, file, indent=2, allow_nan=False)
            file.write("\n")
        print(name, evidence.get("passed", "intake passed"), flush=True)


if __name__ == "__main__":
    main()
