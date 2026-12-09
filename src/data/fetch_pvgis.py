import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]


def fetch_pvgis_hourly_pv_kw_per_kwp(
    lat: float,
    lon: float,
    startyear: int,
    endyear: int,
    tilt_deg: float = 35.0,
    azimuth_deg: float = 0.0,
    loss_percent: float = 14.0,
):
    """
    Fetch PVGIS hourly PV power time series using seriescalc.
    Returns PV power in kW for a reference PV system of 1 kWp (peakpower=1).

    Notes:
    - PVGIS 'time' strings look like 'YYYYMMDD:HHMM'
    - Output power 'P' is typically in W -> converted to kW
    """
    base = "https://re.jrc.ec.europa.eu/api/v5_2/seriescalc"
    params = {
        "lat": lat,
        "lon": lon,
        "startyear": startyear,
        "endyear": endyear,
        "pvcalculation": 1,
        "peakpower": 1,  # 1 kWp reference
        "loss": loss_percent,
        "angle": tilt_deg,
        "aspect": azimuth_deg,
        "outputformat": "json",
    }
    url = base + "?" + urllib.parse.urlencode(params)

    with urllib.request.urlopen(url) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    hourly = data["outputs"]["hourly"]

    # Parse PVGIS time strings and create UTC index
    t = pd.to_datetime([row["time"] for row in hourly], format="%Y%m%d:%H%M", utc=True)

    # P is in W for the specified peakpower; convert to kW
    p_kw_per_kwp = pd.Series([row["P"] for row in hourly], index=t, name="pv_kw_per_kwp") / 1000.0
    p_kw_per_kwp = p_kw_per_kwp.sort_index()

    return p_kw_per_kwp


def build_and_save_pv_generation(
    load_csv: str,
    out_csv: str,
    pv_capacity_kw: float,
    lat: float,
    lon: float,
    tilt_deg: float = 35.0,
    azimuth_deg: float = 0.0,
    loss_percent: float = 14.0,
):
    """
    Build PV generation aligned to the community load timeline.
    - Reads the processed UK-DALE community load CSV to get the exact datetime index
    - Fetches PVGIS hourly PV power (per 1 kWp)
    - Scales to pv_capacity_kw
    - Resamples to 30-min and aligns exactly to load index
    - Saves data/processed/pv_generation_30min.csv
    """
    load_path = BASE_DIR / load_csv
    out_path = BASE_DIR / out_csv
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load index from community load (authoritative timeline)
    load_df = pd.read_csv(load_path, parse_dates=["datetime"])
    load_df["datetime"] = pd.to_datetime(load_df["datetime"], utc=True)
    load_df = load_df.set_index("datetime").sort_index()

    start_dt = load_df.index.min()
    end_dt = load_df.index.max()

    # PVGIS fetch range must cover the load time span (year(s))
    startyear = int(start_dt.year)
    endyear = int(end_dt.year)

    pv_per_kwp = fetch_pvgis_hourly_pv_kw_per_kwp(
        lat=lat,
        lon=lon,
        startyear=startyear,
        endyear=endyear,
        tilt_deg=tilt_deg,
        azimuth_deg=azimuth_deg,
        loss_percent=loss_percent,
    )

    # Scale from kW per 1 kWp to installed PV capacity (kW)
    pv_kw = pv_per_kwp * float(pv_capacity_kw)
    pv_kw.name = "pv_kw"

    # Match load frequency (infer 30min) and align to load index
    # PVGIS is hourly -> resample to 30 minutes
    pv_kw = pv_kw.resample("30min").mean()

    # Slice to exact load window and align to exact timestamps
    pv_kw = pv_kw.loc[start_dt:end_dt]
    pv_kw = pv_kw.reindex(load_df.index)

    # Fill minor gaps if any (should be rare)
    pv_kw = pv_kw.interpolate(limit=2)

    pv_kw.to_csv(out_path, index_label="datetime")

    print("Saved:", out_path)
    print("Start:", pv_kw.index.min())
    print("End:", pv_kw.index.max())
    print("Samples:", len(pv_kw))


if __name__ == "__main__":
    # London approximation (use central London; sufficient given UK-DALE location statement)
    # You can refine lat/lon later, but keep fixed for reproducibility.
    LONDON_LAT = 51.5074
    LONDON_LON = -0.1278

    build_and_save_pv_generation(
        load_csv="data/processed/community_load_30min.csv",
        out_csv="data/processed/pv_generation_30min.csv",
        pv_capacity_kw=200,      # must match configs/paper.yaml system.pv.capacity_kw
        lat=LONDON_LAT,
        lon=LONDON_LON,
        tilt_deg=35,
        azimuth_deg=0,
        loss_percent=14,
    )