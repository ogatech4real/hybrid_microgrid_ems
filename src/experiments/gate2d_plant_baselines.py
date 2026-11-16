"""Gate 2D: decision-grade *screening* baseline (not dispatch or fitted generator curve).

Measured 2019 electricity *sales* plus reconstructed hourly demand; separate,
FY2024 AEA annual aggregate generation/fuel as a non-contemporaneous anchor.
No electricity dispatch, chronological commitment, cold-weather availability,
or observed hourly load is claimed. Decisions are conditional engineering candidates.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from src.experiments.gate2_community_foundation import load_monthly_sales, load_nsrdb_polar, reconstruct_hourly_sales, sha256
from src.experiments.gate2c_adequacy import pv_tilted_kw, dispatch_screen

# FY2024 AEA report figures: NOT the 2019 demand/weather year.
FY24_DIESEL_GENERATION_KWH = 558567.0
FY24_DIESEL_US_GALLONS = 40957.0
LITRES_PER_US_GALLON = 3.785411784
FY24_DIESEL_LITRES = FY24_DIESEL_US_GALLONS * LITRES_PER_US_GALLON
REFERENCE_L_PER_KWH = FY24_DIESEL_LITRES / FY24_DIESEL_GENERATION_KWH

# Predeclare engineering alternatives. These are not recommendations or optimised capacities.
PLANTS = (
    {'plant_id':'P0_diesel_only_counterfactual','pv_kw':0,'battery_kwh':0,'h2_tank_kg':0},
    {'plant_id':'P1_pv200_battery400','pv_kw':200,'battery_kwh':400,'h2_tank_kg':0},
    {'plant_id':'P2_pv400_battery400','pv_kw':400,'battery_kwh':400,'h2_tank_kg':0},
    {'plant_id':'P3_pv400_battery800','pv_kw':400,'battery_kwh':800,'h2_tank_kg':0},
    {'plant_id':'P4_pv400_battery400_h2_100','pv_kw':400,'battery_kwh':400,'h2_tank_kg':100},
    {'plant_id':'P5_pv600_battery800_h2_250','pv_kw':600,'battery_kwh':800,'h2_tank_kg':250},
)



def experiment_freeze() -> dict:
    """Predeclared comparison protocol, not validated installation or capacity choice."""
    return {
        'status':'FROZEN_COMPARISON_PROTOCOL_NOT_APPROVED_PLANT_SIZING',
        'community':'Shageluk', 'case_year':2019,
        'primary_plant_ids':['P2_pv400_battery400','P3_pv400_battery800',
                             'P4_pv400_battery400_h2_100'],
        'supplementary_plant_ids':['P0_diesel_only_counterfactual',
                                   'P1_pv200_battery400','P5_pv600_battery800_h2_250'],
        'plant_parameters':{p['plant_id']:p for p in PLANTS},
        'controls':{'P2_vs_P4':'equal PV and battery, hydrogen added',
                    'P2_vs_P3':'equal PV, doubled battery without hydrogen'},
        'demand_profiles':['flat','evening_peak','dual_peak'],
        'loss_fractions':[0.,.05,.12], 'pv_tilt_deg':60.,
        'assumed_diesel_rating_kw':200., 'diesel_rating_verified':False,
        'fuel_curve_identified':False,
        'observed_hourly_load':False,
        'winter_derating_validated':False,
        'no_paper_claim_of_real_installed_plant':True,
        'gate3_rule':'compare controllers only at identical plant, load and weather'
    }

def fuel_anchor_curve(phi0_lph: float, assumed_mean_on_kw: float) -> dict:
    """Identify conditional slope at ASSUMED mean output (not statistical fit).

    Annual fuel and generation form only one equation; slope and intercept
    cannot both be estimated uniquely without recorded generator operating hours.
    """
    if not (0 <= phi0_lph <= 30 and assumed_mean_on_kw > 0):
        raise ValueError('Invalid assumed intercept or on-state output')
    phi1 = REFERENCE_L_PER_KWH - phi0_lph / assumed_mean_on_kw
    if phi1 <= 0:
        raise ValueError('Infeasible slope under these assumptions')
    hours = FY24_DIESEL_GENERATION_KWH / assumed_mean_on_kw
    if hours > 8760 + 1e-9:
        raise ValueError('Single-generator implied annual operating hours exceed 8760')
    liters = phi0_lph * hours + phi1 * FY24_DIESEL_GENERATION_KWH
    return {'assumed_mean_on_kw':assumed_mean_on_kw,'assumed_phi0_lph':phi0_lph,
            'conditional_phi1_lph_per_kw':phi1,'implied_operating_hours':hours,
            'reconstructed_fy24_litres':liters,'reference_fy24_litres':FY24_DIESEL_LITRES}


def fuel_proxy_from_screen(residual_mwh: float, residual_hours: int,
                           phi0_lph: float = 3., phi1_lph_per_kw: float = .22) -> float:
    """Non-dispatch conditional surrogate: assumes zero minimum-load waste.

    Not an actual lower bound if stops/starts, spill, and duty cycle vary.
    The caller MUST label this as an unvalidated *proxy* rather than fuel savings.
    """
    if residual_mwh < 0 or residual_hours < 0 or phi0_lph < 0 or phi1_lph_per_kw < 0:
        raise ValueError('Negative proxy inputs')
    return (phi0_lph*residual_hours + phi1_lph_per_kw*residual_mwh*1000.)


def build(monthly_path:Path, solar_path:Path, out:Path, community:str='Shageluk', year:int=2019):
    if year != 2019 or community.casefold() != 'shageluk':
        raise ValueError('Gate 2D FY24 reference and 2019 screen are explicitly Shageluk 2019 only')
    monthly=load_monthly_sales(monthly_path,community,year)
    solar=load_nsrdb_polar(solar_path,year)
    if len(solar) != 8760:
        raise ValueError('2019 must have all 8760 UTC hourly observations')
    out.mkdir(parents=True,exist_ok=True)
    cache={0:pd.Series(np.zeros(len(solar)),index=solar.index)}
    for kw in sorted({p['pv_kw'] for p in PLANTS}-{0}):
        cache[kw]=pv_tilted_kw(solar,kw,tilt_deg=60.)
    rows=[]
    for shape in ('flat','evening_peak','dual_peak'):
        load_sales=reconstruct_hourly_sales(monthly,year,shape)
        for losses in (0.,.05,.12):
            load=load_sales/(1-losses)
            for plant in PLANTS:
                pv=cache[plant['pv_kw']]
                d=dispatch_screen(load,pv,battery_kwh=plant['battery_kwh'],h2_kg=plant['h2_tank_kg'])
                rows.append({**plant,'scenario':shape,'assumed_loss_fraction':losses,
                    'annual_customer_sales_mwh':float(load_sales.sum()/1000),
                    'modelled_bus_demand_mwh':float(load.sum()/1000),
                    'modelled_pv_mwh':float(pv.sum()/1000),
                    'diesel_rating_assumed_kw':200., 'generator_nameplate_adequate_screen':d['residual_peak_kw']<=200.,
                    'diesel_fuel_proxy_l_NOT_VALIDATED':fuel_proxy_from_screen(d['residual_diesel_like_mwh'],d['residual_hours']),
                    **d})
    df=pd.DataFrame(rows)
    df.to_csv(out/'candidate_comparisons.csv',index=False)
    group=df.groupby('plant_id',sort=False).agg(
        min_residual_mwh=('residual_diesel_like_mwh','min'),
        max_residual_mwh=('residual_diesel_like_mwh','max'),
        min_fuel_proxy_l=('diesel_fuel_proxy_l_NOT_VALIDATED','min'),
        max_fuel_proxy_l=('diesel_fuel_proxy_l_NOT_VALIDATED','max'),
        worst_residual_peak_kw=('residual_peak_kw','max'),
        all_nameplate_screen_ok=('generator_nameplate_adequate_screen','all'),
        mean_fc_output_mwh=('fuelcell_output_mwh','mean'),
        mean_h2_produced_kg=('h2_generated_kg','mean'),
        mean_h2_end_kg=('h2_final_kg','mean')).reset_index()
    group.to_csv(out/'uncertainty_envelopes.csv',index=False)
    anchors, rejected = [], []
    for on_kw in (60., 100., 140.):
        for phi0 in (0., 3., 6.):
            try:
                anchors.append(fuel_anchor_curve(phi0, on_kw))
            except ValueError as exc:
                rejected.append({'assumed_mean_on_kw':on_kw, 'assumed_phi0_lph':phi0,
                                 'rejection_reason':str(exc)})
    pd.DataFrame(anchors).to_csv(out/'fy2024_diesel_aggregate_identifiability.csv',index=False)
    pd.DataFrame(rejected).to_csv(out/'fy2024_diesel_rejected_assumptions.csv',index=False)
    (out/'gate2d_experiment_freeze.json').write_text(json.dumps(experiment_freeze(),indent=2)+'\n',encoding='utf8')
    sample=df[(df.scenario=='evening_peak')&(df.assumed_loss_fraction==.05)].copy()
    sample.to_csv(out/'illustrative_same_profile_comparison.csv',index=False)
    source={str(monthly_path):sha256(monthly_path),str(solar_path):sha256(solar_path)}
    provenance={
       'stage':'Gate 2D plant configuration and conditional benchmark screening',
       'decision':'NO APPROVED CAPACITIES / NO FITTED GENERATOR FUEL CURVE',
       'shageluk_2019_monthly_customer_sales_measured':True,
       '2019_hourly_load_reconstructed_NOT_measured':True,
       '2019_solar_NSRDB_modelled_NOT_site_measured':True,
       '2019_generation_side_demand_measured':False,
       'fy2024_reported_diesel_generation_kwh':FY24_DIESEL_GENERATION_KWH,
       'fy2024_reported_diesel_fuel_US_gal':FY24_DIESEL_US_GALLONS,
       'fy2024_reported_aggregate_L_per_kWh':REFERENCE_L_PER_KWH,
       'cross_year_warning':'FY2024 annual generation/fuel must NOT be paired as 2019 observations',
       'fuel_identifiability':'one observed aggregate cannot determine intercept and slope without run hours; table contains conditional assumptions only',
       'single_generator_max_hours':8760, 'accepted_conditional_fuel_examples':len(anchors),
       'rejected_conditional_fuel_examples':len(rejected),
       'comparison':'hourly PV -> battery -> H2 screen, NO equipment cycling/on-off, diesel fuel estimates are NOT validated operational fuel consumption',
       'diesel_reference_rating_kw':200., 'diesel_rating_status':'assumed; unverified Shageluk plant hardware',
       'temperatures':'cold-weather derating not implemented; operating feasibility unverified',
       'battery_start_soc':.5,'hydrogen_start':'empty','hydrogen_end':'reported; no cyclic operation or seasonal replenishment demonstrated',
       'pv_tilt_deg':60,'pv_model_status':'non-bankable Gate2C simple POA+temperature calculation',
       'source_sha256':source, 'scenario_count':len(df),'case_year':year}
    (out/'gate2d_provenance.json').write_text(json.dumps(provenance,indent=2)+chr(10),encoding='utf8')
    print(f'Gate 2D: {len(df)} predeclared plant screens; outputs={out}')
    print('FY2024 observed aggregate intensity: %.5f L/kWh (not a fuel curve)'%REFERENCE_L_PER_KWH)
    print(sample[['plant_id','modelled_pv_mwh','residual_diesel_like_mwh',
                  'diesel_fuel_proxy_l_NOT_VALIDATED','fuelcell_output_mwh',
                  'h2_final_kg']].to_string(index=False))
    return df


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--monthly-sales',type=Path,default=Path('data/external/public_monthly_sales.csv'))
    p.add_argument('--solar',type=Path,default=Path('data/external/shageluk_nsrdb_polar_2019.csv'))
    p.add_argument('--out',type=Path,default=Path('results/gate2d_baselines'))
    a=p.parse_args()
    build(a.monthly_sales,a.solar,a.out)

if __name__=='__main__': main()
