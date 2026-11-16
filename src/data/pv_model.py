from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np
import pandas as pd

# pvlib is preferred for a physics-based PV model.
# Keep a lightweight fallback so the repository remains runnable if pvlib is missing.
try:  # pragma: no cover
    import pvlib  # type: ignore
except Exception:  # pragma: no cover
    pvlib = None


@dataclass
class PVConfig:
    rated_kw: float
    inverter_eff: float
    tilt: float
    azimuth: float
    latitude: float
    longitude: float


def _pv_fallback_kw(meteo: pd.DataFrame, cfg: PVConfig) -> pd.Series:
    """Fallback PV model (no pvlib).

    AC power ~= rated_kw * (GHI/1000) * inverter_eff * temperature_derate.
    Stable and deterministic; intended for pipeline executability.
    """
    ghi = meteo["ghi"].astype(float).clip(lower=0.0)
    irrad_pu = (ghi / 1000.0).clip(lower=0.0, upper=1.2)

    t_air = meteo["temp_air"].astype(float)
    gamma = -0.0035  # per °C around 25°C
    temp_factor = (1.0 + gamma * (t_air - 25.0)).clip(lower=0.0, upper=1.1)

    dc_kw = cfg.rated_kw * irrad_pu * temp_factor
    ac_kw = (dc_kw * float(cfg.inverter_eff)).clip(lower=0.0)
    return ac_kw.rename("pv_kw")


def _sapm_cell_compat(poa_global: pd.Series, temp_air: pd.Series, wind_speed: pd.Series) -> pd.Series:
    """Call pvlib.temperature.sapm_cell across pvlib API versions."""
    sig = inspect.signature(pvlib.temperature.sapm_cell)  # type: ignore[union-attr]
    params = set(sig.parameters)

    # Some pvlib versions require a,b,deltaT.
    if {"a", "b", "deltaT"}.issubset(params):
        tparams = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"]["open_rack_glass_glass"]  # type: ignore[union-attr]
        return pvlib.temperature.sapm_cell(
            poa_global,
            temp_air,
            wind_speed,
            tparams["a"],
            tparams["b"],
            tparams["deltaT"],
        )  # type: ignore[union-attr]

    # Most common signature.
    return pvlib.temperature.sapm_cell(poa_global, temp_air, wind_speed)  # type: ignore[union-attr]


def estimate_pv_ac_kw(meteo: pd.DataFrame, cfg: PVConfig) -> pd.Series:
    """Estimate PV AC power (kW) from meteorology.

    Inputs required in `meteo`: columns [ghi, temp_air] and optionally [wind_speed].
    """
    if pvlib is None:  # pragma: no cover
        return _pv_fallback_kw(meteo, cfg)

    loc = pvlib.location.Location(cfg.latitude, cfg.longitude)  # type: ignore[union-attr]
    times = meteo.index

    solpos = loc.get_solarposition(times)
    dni_extra = pvlib.irradiance.get_extra_radiation(times)  # type: ignore[union-attr]

    # Split GHI into DNI/DHI using Erbs
    erbs = pvlib.irradiance.erbs(meteo["ghi"], solpos["zenith"], times)  # type: ignore[union-attr]
    dhi = erbs["dhi"].fillna(0.0)

    cosz = np.maximum(np.cos(np.deg2rad(solpos["zenith"])), 1e-6)
    dni = ((meteo["ghi"] - dhi) / cosz).clip(lower=0.0)

    poa = pvlib.irradiance.get_total_irradiance(  # type: ignore[union-attr]
        surface_tilt=cfg.tilt,
        surface_azimuth=cfg.azimuth,
        dni=dni,
        ghi=meteo["ghi"],
        dhi=dhi,
        solar_zenith=solpos["zenith"],
        solar_azimuth=solpos["azimuth"],
        dni_extra=dni_extra,
    )

    poa_irr = poa["poa_global"].fillna(0.0)

    wind = (
        meteo["wind_speed"].astype(float)
        if "wind_speed" in meteo.columns
        else pd.Series(1.0, index=times)
    )

    temp_cell = _sapm_cell_compat(poa_irr, meteo["temp_air"].astype(float), wind)

    pdc = pvlib.pvsystem.pvwatts_dc(  # type: ignore[union-attr]
        poa_irr,
        temp_cell,
        pdc0=cfg.rated_kw * 1000.0,
        gamma_pdc=-0.003,
    )
    pac = pvlib.inverter.pvwatts(  # type: ignore[union-attr]
        pdc,
        pdc0=cfg.rated_kw * 1000.0,
        eta_inv_nom=float(cfg.inverter_eff),
    )

    return (pac / 1000.0).clip(lower=0.0).rename("pv_kw")
