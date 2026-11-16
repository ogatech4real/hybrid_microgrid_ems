
from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import pandas as pd

from ..data.loaders import load_load_csv, load_meteo_csv
from ..data.pv_model import PVConfig, estimate_pv_ac_kw
from ..models.battery import BatteryParams, BatteryState
from ..models.diesel import DieselParams, DieselState
from ..models.electrolyzer import ElectrolyzerParams, ElectrolyzerState
from ..models.fuelcell import FuelCellParams, FuelCellState
from ..models.hydrogen import HydrogenParams, HydrogenState
from ..sim.microgrid_simulator import MicrogridParams, MicrogridState


def _resolve(cfg: Dict[str, Any], p: str) -> str:
    pp = os.path.expanduser(str(p))
    if os.path.isabs(pp):
        return pp
    root = cfg.get("__project_root")
    return os.path.join(root, pp) if root else pp


def build(cfg: Dict[str, Any]) -> Tuple[MicrogridParams, MicrogridState]:
    dt_h = float(cfg["project"]["timestep_minutes"]) / 60.0
    bat_raw = dict(cfg["battery"])
    soc_init = float(bat_raw.pop("soc_init", cfg["project"].get("battery_soc_init", 0.6)))
    h2_raw = dict(cfg["hydrogen"])
    tank_init_kg = float(h2_raw.pop("tank_init_kg", cfg["project"].get("hydrogen_tank_init_kg", 0.5 * float(h2_raw.get("tank_kg", 0.0)))))

    prm = MicrogridParams(
        dt_h=dt_h,
        battery=BatteryParams(**bat_raw),
        hydrogen=HydrogenParams(**h2_raw),
        electrolyzer=ElectrolyzerParams(**cfg["electrolyzer"]),
        fuelcell=FuelCellParams(**cfg["fuelcell"]),
        diesel=DieselParams(**cfg["diesel"]),
    )
    st0 = MicrogridState(
        battery=BatteryState(soc_init),
        h2=HydrogenState(tank_init_kg),
        el=ElectrolyzerState(0, 0.0),
        fc=FuelCellState(0, 0.0),
        dg=DieselState(0, 0, int(cfg["diesel"]["min_down_steps"])),
    )
    return prm, st0


def dataset(cfg: Dict[str, Any]) -> pd.DataFrame:
    tz = cfg["project"]["timezone"]
    freq = f"{int(cfg['project']['timestep_minutes'])}min"
    scale = float(cfg["data"].get("community_scale", 1.0))

    load = load_load_csv(
        _resolve(cfg, cfg["data"]["load_csv"]),
        cfg["data"]["load_time_col"],
        cfg["data"]["load_power_col_kw"],
        tz,
        freq,
        scale,
    )
    met = load_meteo_csv(
        _resolve(cfg, cfg["data"]["meteo_csv"]),
        cfg["data"]["meteo_time_col"],
        cfg["data"]["ghi_col"],
        cfg["data"]["temp_air_col"],
        tz,
        freq,
        cfg["data"].get("wind_speed_col"),
    )
    pv = estimate_pv_ac_kw(met, PVConfig(**cfg["pv"]))
    df = pd.concat([load, pv, met], axis=1).dropna()

    # Hard scientific sanity checks.
    min_rows = int(cfg.get("validation", {}).get("require_min_rows", 1000))
    if len(df) < min_rows:
        raise ValueError(
            f"Dataset has only {len(df)} rows, below the required minimum of {min_rows}. "
            f"Current processed load/meteo files represent too short a period for a manuscript-grade run."
        )

    median_load = float(df["load_kw"].median())
    if median_load > 1000.0:
        raise ValueError(
            f"Median load {median_load:.2f} kW is implausibly large for the configured microgrid. "
            f"This usually means the processed load is still in watts or over-scaled."
        )

    coverage_days = (df.index.max() - df.index.min()).total_seconds() / 86400.0
    cfg.setdefault("__data_audit", {})
    cfg["__data_audit"].update(dict(rows=len(df), coverage_days=coverage_days, median_load_kw=median_load))
    return df


def results_dir(cfg: Dict[str, Any]) -> str:
    out = _resolve(cfg, cfg["project"].get("results_dir", "results"))
    os.makedirs(out, exist_ok=True)
    return out
