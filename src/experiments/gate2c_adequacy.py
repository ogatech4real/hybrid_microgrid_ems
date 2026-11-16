"""Gate 2C: transparent, non-optimised adequacy and technology feasibility screen.

All electricity loads are modelled from OBSERVED monthly CUSTOMER SALES;
`uplift` is explicitly an unvalidated sensitivity parameter, not measured losses.
PV is a solar-position + isotropic-sky, temperature-derated calculation,
NOT a validated inverter/string/snow/shading model. Hydrogen is not assumed
feasible just because annual PV energy exceeds demand.

Hourly dispatch heuristic: PV -> customer load, PV excess -> battery ->
electrolyser -> curtailment; deficits -> battery -> fuel cell -> diesel-like
residual. It is solely an engineering screen, not a controller comparison.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from src.experiments.gate2_community_foundation import load_monthly_sales, load_nsrdb_polar, reconstruct_hourly_sales, sha256

LAT, LON = 62.65537035, -159.53059767


def solar_position_approx(index: pd.DatetimeIndex, latitude: float = LAT, longitude: float = LON):
    """NOAA fractional-year solar approximation, UTC; degrees. screening only."""
    if index.tz is None:
        raise ValueError('Timestamp must be timezone-aware UTC')
    utc = index.tz_convert('UTC')
    day = utc.dayofyear.to_numpy(dtype=float)
    hour = utc.hour.to_numpy(dtype=float) + utc.minute.to_numpy(dtype=float) / 60
    gamma = 2 * np.pi / 365 * (day - 1 + (hour - 12) / 24)
    eq = 229.18 * (0.000075 + 0.001868*np.cos(gamma) - 0.032077*np.sin(gamma)
                   - 0.014615*np.cos(2*gamma) - 0.040849*np.sin(2*gamma))
    dec = (0.006918 - 0.399912*np.cos(gamma) + 0.070257*np.sin(gamma)
           - 0.006758*np.cos(2*gamma) + 0.000907*np.sin(2*gamma)
           - 0.002697*np.cos(3*gamma) + 0.00148*np.sin(3*gamma))
    ha = np.deg2rad((hour * 60 + eq + 4 * longitude)/4 - 180)
    lat = np.deg2rad(latitude)
    up = np.sin(lat)*np.sin(dec) + np.cos(lat)*np.cos(dec)*np.cos(ha)
    east = -np.cos(dec)*np.sin(ha)
    north = np.cos(lat)*np.sin(dec) - np.sin(lat)*np.cos(dec)*np.cos(ha)
    return np.maximum(0,up), east, north


def pv_tilted_kw(solar: pd.DataFrame, capacity_kw: float, tilt_deg: float = 60.,
                 performance_ratio: float = .82, temp_coefficient: float = -.004,
                 noct_c: float = 45., albedo: float = .2) -> pd.Series:
    """Isotropic diffuse POA and simple NOCT temperature correction.

    GHI,DNI,DHI must be W/m2. DNI interpreted on direct normal plane.
    Outputs capped at rated AC nameplate for screening; snow/shading/inverter
    performance not individually resolved. South-facing tilt, no tracking.
    """
    if not (capacity_kw > 0 and 0 <= tilt_deg <= 90 and 0 < performance_ratio <= 1
            and -.02 < temp_coefficient <= 0 and 20 <= noct_c <= 70 and 0 <= albedo <= 1):
        raise ValueError('Invalid photovoltaic assumptions')
    up, east, north = solar_position_approx(solar.index)
    tilt = np.deg2rad(tilt_deg)
    # Equator facing (south) array normal at latitude > 0
    incidence = np.maximum(0, up*np.cos(tilt) - north*np.sin(tilt))
    ghi = solar.GHI.to_numpy(float)
    dni = solar.DNI.to_numpy(float)
    dhi = solar.DHI.to_numpy(float)
    poa = dni * incidence + dhi * (1 + np.cos(tilt)) / 2 + ghi * albedo * (1 - np.cos(tilt)) / 2
    poa = np.maximum(poa, 0)
    t_cell = solar.Temperature.to_numpy(float) + (noct_c - 20)/800 * poa
    temp_factor = np.maximum(0, 1 + temp_coefficient*(t_cell-25))
    p = np.minimum(capacity_kw, capacity_kw * poa/1000 * performance_ratio * temp_factor)
    return pd.Series(p, index=solar.index, name='pv_modelled_ac_kw')


def longest_deficit_run(load: np.ndarray, pv: np.ndarray) -> int:
    run, longest = 0, 0
    for value in pv < load - 1e-9:
        run = run + 1 if value else 0
        longest = max(longest,run)
    return longest


def dispatch_screen(load: pd.Series, pv: pd.Series, battery_kwh: float = 0,
                    battery_kw: float = 120, initial_soc: float = .5,
                    soc_min: float = .2, soc_max: float = .9,
                    battery_eta_rt: float = .9, h2_kg: float = 0,
                    electrolyser_kw: float = 80, fuelcell_kw: float = 60,
                    elec_kwh_per_kg: float = 55, fc_kwh_per_kg: float = 18,
                    initial_h2_fraction: float = 0) -> dict:
    """Sequential hourly no-lookahead operation, residual is diesel-like demand.

    H2 initialized EMPTY by default, so generation cannot consume an invented
    initial stock. No inter-year state recharge asserted; electrolyser and FC
    minimum on, starts, degradation, auxiliaries and tank thermal loss excluded.
    """
    if not load.index.equals(pv.index) or load.isna().any() or pv.isna().any():
        raise ValueError('Non-aligned hourly series')
    if (load < 0).any() or (pv < 0).any():
        raise ValueError('Negative power')
    if battery_kwh < 0 or battery_kw <= 0 or h2_kg < 0 or electrolyser_kw <= 0 or fuelcell_kw <= 0:
        raise ValueError('Invalid capacities')
    if not (0 <= soc_min < initial_soc <= soc_max <= 1 and 0 < battery_eta_rt <= 1
            and elec_kwh_per_kg > fc_kwh_per_kg > 0 and 0 <= initial_h2_fraction <= 1):
        raise ValueError('Invalid efficiencies or initial states')
    eta = math.sqrt(battery_eta_rt)
    soc_energy = initial_soc*battery_kwh
    kg = initial_h2_fraction*h2_kg
    residual, curtailed, elec_e, fc_e, batt_chg, batt_dis = [], [], 0.,0.,0.,0.
    h2_prod = 0.
    for demand, generated in zip(load.to_numpy(float),pv.to_numpy(float)):
        excess = max(0., generated - demand)
        deficit = max(0., demand - generated)
        if excess:
            chg = min(excess,battery_kw,max(0,(soc_max*battery_kwh-soc_energy)/eta))
            soc_energy += chg*eta
            excess -= chg
            batt_chg += chg
            el = min(excess,electrolyser_kw,max(0,(h2_kg-kg)*elec_kwh_per_kg))
            kg += el/elec_kwh_per_kg
            h2_prod += el/elec_kwh_per_kg
            elec_e += el
            excess -= el
        if deficit:
            dis = min(deficit,battery_kw,max(0,(soc_energy-soc_min*battery_kwh)*eta))
            soc_energy -= dis/eta
            deficit -= dis
            batt_dis += dis
            fc = min(deficit,fuelcell_kw,kg*fc_kwh_per_kg)
            kg -= fc/fc_kwh_per_kg
            fc_e += fc
            deficit -= fc
        residual.append(deficit)
        curtailed.append(excess)
    return {'residual_diesel_like_mwh':sum(residual)/1000,
            'residual_peak_kw':max(residual),'residual_hours':int(np.count_nonzero(np.array(residual)>1e-8)),
            'pv_curtailed_mwh':sum(curtailed)/1000,'battery_charged_mwh':batt_chg/1000,
            'battery_discharged_mwh':batt_dis/1000, 'electrolyser_input_mwh':elec_e/1000,
            'h2_generated_kg':h2_prod,'fuelcell_output_mwh':fc_e/1000,
            'h2_final_kg':kg,'battery_final_soc':(soc_energy/battery_kwh if battery_kwh else None)}


def build(monthly_path: Path, solar_path: Path, out: Path, community='Shageluk',year=2019):
    monthly=load_monthly_sales(monthly_path,community,year)
    solar=load_nsrdb_polar(solar_path,year)
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    pv_cache={}
    for capacity in [100,200,300,400,600,800]:
        for tilt in [45,60]:
            pv_cache[(capacity,tilt)]=pv_tilted_kw(solar,capacity,tilt)
    for shape in ['flat','evening_peak','dual_peak']:
        sales_kw=reconstruct_hourly_sales(monthly,year,shape)
        for loss_uplift in [0.,.05,.12]:
            load=sales_kw/(1-loss_uplift)
            for (capacity,tilt), pv in pv_cache.items():
                gap=np.maximum(0,load.to_numpy()-pv.to_numpy())
                surplus=np.maximum(0,pv.to_numpy()-load.to_numpy())
                monthly_gap=pd.Series(gap,index=load.index).resample('MS').sum()/1000
                for batt,h2 in [(0,0),(200,0),(400,0),(400,100),(800,250)]:
                    d=dispatch_screen(load,pv,battery_kwh=batt,h2_kg=h2)
                    rows.append(dict(scenario=shape,sales_to_bus_uplift_fraction=loss_uplift,
                        pv_kw=capacity,tilt_deg=tilt,battery_kwh=batt,h2_tank_kg=h2,
                        sales_mwh=float(sales_kw.sum()/1000),modelled_bus_load_mwh=float(load.sum()/1000),
                        modelled_pv_mwh=float(pv.sum()/1000),gross_instantaneous_deficit_mwh=float(gap.sum()/1000),
                        gross_instantaneous_surplus_mwh=float(surplus.sum()/1000),
                        longest_gross_deficit_hours=longest_deficit_run(load.to_numpy(),pv.to_numpy()),
                        worst_month_gross_deficit_mwh=float(monthly_gap.max()),**d))
    df=pd.DataFrame(rows)
    df.to_csv(out/'screening_all_scenarios.csv',index=False)
    summary=df[(df.scenario=='evening_peak') & (df.sales_to_bus_uplift_fraction==.05) &
               (df.tilt_deg==60) & (df.battery_kwh==0) & (df.h2_tank_kg==0)]
    summary.to_csv(out/'illustrative_no_storage_pv_screen.csv',index=False)
    hourly=pd.DataFrame({'timestamp_utc':solar.index.astype(str),'GHI_W_m2':solar.GHI.to_numpy(),
                         'DNI_W_m2':solar.DNI.to_numpy(),'DHI_W_m2':solar.DHI.to_numpy(),
                         'temperature_c':solar.Temperature.to_numpy(),
                         'pv_100kw_60deg_screen_kw':pv_cache[(100,60)].to_numpy()})
    hourly.to_csv(out/'solar_tilted_hourly_screen.csv',index=False)
    provenance={'case_status':'engineering_screen_NOT_approved_sizing',
       'community':community,'year':year,'monthly_sales_measured':True,
       'subhourly_load_measured':False,'generation_side_load_measured':False,
       'solar_irradiance': 'NSRDB polar gridded model, hourly, not site measurement',
       'pv_model':'NOAA approx solar position, isotropic diffuse, NOCT, 60/45 degree south-facing, not bankable validation',
       'loss_uplift_fraction_assumed':[0.,.05,.12],
       'battery_efficiency_round_trip_assumed':.9,'battery_power_kw_assumed':120,
       'h2_electrolyser_kw_assumed':80,'h2_fuelcell_kw_assumed':60,
       'electrolyser_kwh_per_kg_assumed':55,'fuelcell_kwh_per_kg_assumed':18,
       'hydrogen_initial_inventory':'empty','constraints_missing':['snow','shading','snow_soiling','PV mismatch',
       'inverter efficiency curve','generator minimum loading','fuel curve','storage thermal management',
       'battery degradation','electrolyser/FC minimum loading and on/off','daily load peak validation','weather extremes beyond one year'],
       'primary_input_sha256':{str(monthly_path):sha256(monthly_path),str(solar_path):sha256(solar_path)},
       'dataset_rows':len(solar),'number_of_screens':len(df)}
    (out/'gate2c_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    print(f'Gate 2C: {len(df)} engineering screens; outputs={out}')
    print(summary[['pv_kw','modelled_pv_mwh','gross_instantaneous_deficit_mwh',
                   'gross_instantaneous_surplus_mwh','longest_gross_deficit_hours']].to_string(index=False))
    return provenance


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--monthly-sales',type=Path,default=Path('data/external/public_monthly_sales.csv'))
    p.add_argument('--solar',type=Path,default=Path('data/external/shageluk_nsrdb_polar_2019.csv'))
    p.add_argument('--out',type=Path,default=Path('results/gate2c_adequacy'))
    p.add_argument('--community',default='Shageluk')
    p.add_argument('--year',type=int,default=2019)
    a=p.parse_args()
    build(a.monthly_sales,a.solar,a.out,a.community,a.year)

if __name__=='__main__': main()
