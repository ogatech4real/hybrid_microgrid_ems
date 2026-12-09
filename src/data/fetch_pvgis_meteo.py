from __future__ import annotations
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]


def fetch_pvgis_meteo(lat: float, lon: float, startyear: int, endyear: int) -> pd.DataFrame:

    base = "https://re.jrc.ec.europa.eu/api/v5_2/seriescalc"

    params = {
        "lat": lat,
        "lon": lon,
        "startyear": startyear,
        "endyear": endyear,
        "pvcalculation": 0,
        "outputformat": "json"
    }

    url = base + "?" + urllib.parse.urlencode(params)

    with urllib.request.urlopen(url) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    hourly = data["outputs"]["hourly"]

    times = pd.to_datetime(
        [row["time"] for row in hourly],
        format="%Y%m%d:%H%M",
        utc=True
    )

    df = pd.DataFrame(index=times)

    # PVGIS fields confirmed from your API response
    df["ghi"] = [row["G(i)"] for row in hourly]
    df["temp_air"] = [row["T2m"] for row in hourly]

    if "WS10m" in hourly[0]:
        df["wind_speed"] = [row["WS10m"] for row in hourly]
    else:
        df["wind_speed"] = 1.0

    df = df.sort_index()

    return df


def build_and_save_meteo(load_csv: str, out_csv: str, lat: float, lon: float):

    load_path = BASE_DIR / load_csv
    out_path = BASE_DIR / out_csv
    out_path.parent.mkdir(parents=True, exist_ok=True)

    load = pd.read_csv(load_path, parse_dates=["datetime"])
    load["datetime"] = pd.to_datetime(load["datetime"], utc=True)
    load = load.set_index("datetime")

    startyear = load.index.min().year
    endyear = load.index.max().year

    met = fetch_pvgis_meteo(lat, lon, startyear, endyear)

    # Convert hourly → 30 min
    met = met.resample("30min").interpolate()

    # Match load time window
    met = met.loc[load.index.min():load.index.max()]

    # Align exactly to load timestamps
    met = met.reindex(load.index).interpolate()

    met.to_csv(out_path, index_label="datetime")

    print("Saved:", out_path)
    print("Samples:", len(met))


if __name__ == "__main__":

    LONDON_LAT = 51.5074
    LONDON_LON = -0.1278

    build_and_save_meteo(
        load_csv="data/processed/community_load_30min.csv",
        out_csv="data/processed/pvgis_meteo_30min.csv",
        lat=LONDON_LAT,
        lon=LONDON_LON
    )