import numpy as np
import pandas as pd
import pytest
from src.experiments.gate2_community_foundation import load_monthly_sales,load_nsrdb_polar,reconstruct_hourly_sales,build


def sample_sales(tmp_path, year=2022):
    path=tmp_path/'sales.csv'
    pd.DataFrame({'name':['Shageluk']*12,'year':[year]*12,'month':list(range(1,13)),
                  'total_sales_mwh':[24.0]*12}).to_csv(path,index=False)
    return path


def sample_solar(tmp_path,year=2022):
    idx=pd.date_range(f'{year}-01-01',f'{year+1}-01-01',freq='h',inclusive='left',tz='UTC')
    p=tmp_path/'solar.csv'
    with p.open('w') as f:
        f.write('Source,Location ID\nNSRDB,98765\n')
        f.write('Year,Month,Day,Hour,Minute,GHI,DNI,DHI,Temperature\n')
        for dt in idx:
            ghi=500 if 9<=dt.hour<=16 else 0
            f.write(f'{dt.year},{dt.month},{dt.day},{dt.hour},{dt.minute},{ghi},{ghi*0.8},{ghi*0.2},-5\n')
    return p


def test_month_energy_exact(tmp_path):
    monthly=load_monthly_sales(sample_sales(tmp_path),'Shageluk',2022)
    for s in ('flat','evening_peak','dual_peak'):
        h=reconstruct_hourly_sales(monthly,2022,s)
        assert len(h)==8760 and np.all(h>0)
        np.testing.assert_allclose(h.groupby(h.index.month).sum().to_numpy(),24000.0,rtol=1e-13)


def test_reject_missing_month(tmp_path):
    p=sample_sales(tmp_path)
    df=pd.read_csv(p).iloc[:-1];df.to_csv(p,index=False)
    with pytest.raises(ValueError, match='one observed'):
        load_monthly_sales(p,'Shageluk',2022)


def test_reject_wrong_community(tmp_path):
    with pytest.raises(ValueError):load_monthly_sales(sample_sales(tmp_path),'Other',2022)


def test_reject_duplicate_month(tmp_path):
    p=sample_sales(tmp_path);df=pd.read_csv(p);df.loc[11,'month']=11;df.to_csv(p,index=False)
    with pytest.raises(ValueError):load_monthly_sales(p,'Shageluk',2022)


def test_solar_and_end_to_end(tmp_path):
    solar=sample_solar(tmp_path)
    s=load_nsrdb_polar(solar,2022)
    assert len(s)==8760 and s.GHI.min()==0
    out=tmp_path/'out'
    result=build(sample_sales(tmp_path),solar,out,'Shageluk',2022)
    assert not result['hourly_demand_measured']
    df=pd.read_csv(out/'scenario_resource_screen.csv')
    np.testing.assert_allclose(df.observed_sales_mwh,[288]*3)
    assert df.instantaneous_surplus_mwh.min()>=0


def test_solar_missing_row_rejected(tmp_path):
    solar=sample_solar(tmp_path);lines=solar.read_text().splitlines();solar.write_text('\n'.join(lines[:-1])+'\n')
    with pytest.raises(ValueError, match='all 8760'):
        load_nsrdb_polar(solar,2022)
