"""Evidence-disciplined Gate 2 remote-community dataset construction.

Inputs: observed monthly electricity sales (not generation-side load) and hourly
NSRDB Polar meteorology. Outputs are explicitly *reconstructed*, not measured,
load series. No inputs are silently imputed; no capacity is selected here.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

MONTH_COLS = ('year', 'month', 'total_sales_mwh')
SOLAR_COLS = ('Year', 'Month', 'Day', 'Hour', 'Minute', 'GHI', 'DNI', 'DHI', 'Temperature')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_monthly_sales(path: Path, community: str, year: int) -> pd.DataFrame:
    """Consume an AEDG CSV export (or identically structured selected CSV).

    Required fields year, month, total_sales_mwh. If it includes a name field,
    community filtering is mandatory. Multiple reporting entities per month
    fail closed, requiring an explicit reviewed aggregate outside the tool.
    """
    df = pd.read_csv(path)
    required = set(MONTH_COLS)
    if not required.issubset(df.columns):
        raise ValueError(f'monthly sales missing columns: {sorted(required-set(df.columns))}')
    if 'name' in df.columns:
        df = df[df['name'].astype(str).str.strip().str.casefold() == community.casefold()]
    else:
        raise ValueError('Source must include name column to prove community identity')
    df = df[pd.to_numeric(df.year, errors='coerce') == year].copy()
    df['month'] = pd.to_numeric(df['month'], errors='raise').astype(int)
    df['total_sales_mwh'] = pd.to_numeric(df['total_sales_mwh'], errors='raise')
    if df['month'].duplicated().any() or set(df.month) != set(range(1,13)) or len(df) != 12:
        raise ValueError('Exactly one observed monthly sale value per calendar month is required')
    if df['total_sales_mwh'].isna().any() or (df['total_sales_mwh'] <= 0).any():
        raise ValueError('Monthly electricity sales must be positive finite quantities')
    return df[['month','total_sales_mwh']].sort_values('month').reset_index(drop=True)


def load_nsrdb_polar(path: Path, year: int) -> pd.DataFrame:
    """Read NLR/NSRDB hourly CSV with optional two metadata header rows.

    Dataset must have Year,Month,Day,Hour,Minute,GHI,DNI,DHI,Temperature.
    GHI is horizontal irradiance. No unsupported plane-of-array calculation.
    """
    raw = path.read_text(encoding='utf-8-sig').splitlines()
    header = next((i for i, line in enumerate(raw[:12]) if line.startswith('Year,Month,Day,Hour,Minute,')), None)
    if header is None:
        raise ValueError('NSRDB hourly header not detected; expected Year,Month,Day,Hour,Minute...')
    df = pd.read_csv(path, skiprows=header)
    if not set(SOLAR_COLS).issubset(df.columns):
        raise ValueError(f'NSRDB columns missing: {sorted(set(SOLAR_COLS)-set(df.columns))}')
    df = df.loc[pd.to_numeric(df['Year'], errors='coerce') == year].copy()
    idx = pd.to_datetime(df[['Year','Month','Day','Hour','Minute']].rename(
        columns={'Year':'year','Month':'month','Day':'day','Hour':'hour','Minute':'minute'}), utc=True)
    df.index = pd.DatetimeIndex(idx, name='datetime_utc')
    df = df.sort_index()
    expected = pd.date_range(f'{year}-01-01', f'{year+1}-01-01', freq='h', inclusive='left', tz='UTC')
    if len(df) != len(expected) or not df.index.equals(expected):
        raise ValueError(f'Solar observations must cover all {len(expected)} UTC hourly records of {year} with no duplicates')
    for col in ('GHI','DNI','DHI','Temperature'):
        df[col] = pd.to_numeric(df[col], errors='raise')
        if not np.isfinite(df[col]).all():
            raise ValueError(f'Nonfinite {col} observations')
    if (df[['GHI','DNI','DHI']] < 0).any().any():
        raise ValueError('Negative solar irradiance detected')
    return df[['GHI','DNI','DHI','Temperature']]


def reconstruct_hourly_sales(monthly: pd.DataFrame, year: int, scenario: str) -> pd.Series:
    """Constrained, illustrative temporal disaggregation, NOT measured loads.

    For each month, hourly demand is normalized exactly to observed energy.
    Three transparent possible shapes; not empirically calibrated daily peaks.
    """
    if scenario not in ('flat', 'evening_peak', 'dual_peak'):
        raise ValueError('Unknown shape scenario')
    index = pd.date_range(f'{year}-01-01', f'{year+1}-01-01', freq='h', inclusive='left',tz='UTC')
    h = index.hour.to_numpy()
    if scenario == 'flat':
        shape = np.ones(len(index))
    elif scenario == 'evening_peak':
        shape = 0.70 + 0.70*np.exp(-0.5*((h-19)/3.5)**2)
    else:
        shape = 0.70 + 0.42*np.exp(-0.5*((h-8)/2.5)**2) + 0.55*np.exp(-0.5*((h-19)/3.2)**2)
    s = pd.Series(shape, index=index, dtype=float)
    for month, mwh in monthly[['month','total_sales_mwh']].itertuples(index=False,name=None):
        mask = (s.index.month == month)
        s.loc[mask] *= (float(mwh)*1000.0)/float(s.loc[mask].sum())
    s.name = 'reconstructed_sales_equivalent_kw'
    return s


def pv_horizontal_screen(solar: pd.DataFrame, rating_kw: float, performance_ratio: float = 0.8) -> pd.Series:
    """Explicit HORIZONTAL PV energy-only screen, not tilted-array yield model.

    GHI/1000 * capacity * PR. No use of DNI/DHI transposition here. This is
    intended solely for early resource plausibility and must not substitute
    for site-specific tilted-array modelling during final case design.
    """
    if rating_kw <= 0 or not (0 < performance_ratio <= 1):
        raise ValueError('Invalid capacity or performance ratio')
    p = rating_kw * (solar['GHI'] / 1000.0).clip(0,1.5) * performance_ratio
    p.name = 'screened_horizontal_pv_kw'
    return p


def build(monthly_path: Path, solar_path: Path, out: Path, community: str, year: int,
          pv_kw: float = 100.0, pr: float = 0.8) -> dict:
    sales = load_monthly_sales(monthly_path, community, year)
    solar = load_nsrdb_polar(solar_path,year)
    pv = pv_horizontal_screen(solar,pv_kw,pr)
    out.mkdir(parents=True,exist_ok=True)
    sales.to_csv(out/'observed_monthly_sales.csv',index=False)
    solar.to_csv(out/'nsrdb_hourly_utc.csv',index_label='datetime_utc')
    comparison=[]
    for scenario in ('flat','evening_peak','dual_peak'):
        demand = reconstruct_hourly_sales(sales,year,scenario)
        df = pd.DataFrame({'datetime_utc':solar.index, 'reconstructed_sales_equivalent_kw':demand.to_numpy(),
                           'screened_horizontal_pv_kw':pv.to_numpy(), 'scenario':scenario})
        df.to_csv(out/f'hourly_{scenario}.csv',index=False)
        surplus=(pv-demand).clip(lower=0).sum()/1000
        deficit=(demand-pv).clip(lower=0).sum()/1000
        comparison.append({'scenario':scenario,'observed_sales_mwh':round(float(sales.total_sales_mwh.sum()),6),
                           'horizontal_pv_screen_mwh':round(float(pv.sum()/1000),6),
                           'instantaneous_surplus_mwh':round(float(surplus),6),
                           'instantaneous_deficit_mwh':round(float(deficit),6),
                           'load_peak_kw_synthetic':round(float(demand.max()),6)})
    pd.DataFrame(comparison).to_csv(out/'scenario_resource_screen.csv',index=False)
    status={'community':community,'year':year,'case_status':'provisional_reconstructed_community_sales_load',
            'hourly_demand_measured':False,'monthly_sales_measured':True,
            'generation_side_load_validated':False,'pv_generation_measured':False,
            'pv_screen':'horizontal GHI screen only; NOT a tilted-array PV model',
            'year_aligned':True,'input_sha256':{str(monthly_path):sha256(monthly_path),str(solar_path):sha256(solar_path)},
            'assumptions':{'pv_rating_kw_for_screen_only':pv_kw,'pv_performance_ratio_screen_only':pr,
             'no_losses_uplift_from_sales_to_bus_load':True, 'shape_scenarios':'illustrative, not calibrated to observed peaks'},
            'cautions':['Monthly electricity sales are not generation-side demand',
             'Synthetic daily profile variants are not validated against subhourly observations',
             'Resource screen cannot substantiate diesel-free feasibility or hydrogen economics']}
    (out/'data_provenance.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    return status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--monthly-sales',type=Path,required=True)
    p.add_argument('--solar',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('results/gate2_community_foundation'))
    p.add_argument('--community',default='Shageluk');p.add_argument('--year',type=int,default=2022)
    p.add_argument('--pv-kw',type=float,default=100.0)
    p.add_argument('--performance-ratio',type=float,default=0.8)
    a=p.parse_args()
    info=build(a.monthly_sales,a.solar,a.out,a.community,a.year,a.pv_kw,a.performance_ratio)
    print('Gate 2 foundation:',info['case_status'],'outputs=',a.out)
    print(pd.read_csv(a.out/'scenario_resource_screen.csv').to_string(index=False))

if __name__=='__main__':main()
