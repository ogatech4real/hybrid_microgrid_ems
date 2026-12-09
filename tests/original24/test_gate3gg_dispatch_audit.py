import pandas as pd
from src.experiments.gate3gg_dispatch_audit import boundary_class,compare_scenarios

def test_boundary_pass():
    assert boundary_class(.495,1.75,.5,2.,True)=='STRICT_PASS'

def test_boundary_near_not_reclassified_as_pass():
    assert boundary_class(.495,1.749999807,.5,2.,False)=='NUMERICAL_NEAR_BOUNDARY_FAIL'

def test_material_target_failure():
    assert boundary_class(.4,1.,.5,2.,False)=='MATERIAL_TARGET_FAIL'

def test_empty_pairing():
    cols=['profile','offset','target_soc','target_h2_kg','scenario','step_index']
    assert compare_scenarios(pd.DataFrame(columns=cols)).empty

def test_paired_hours_preserve_measurement():
    keys=['profile','offset','target_soc','target_h2_kg','scenario','step_index']
    power=('p_dg_kw','p_bat_ch_kw','p_bat_dis_kw','p_el_kw','p_fc_kw','p_pv_curt_kw','p_pv_used_kw','p_unserved_kw','diesel_fuel_l','bat_throughput_kwh','h2_produced_kg','h2_consumed_kg','soc','h2_kg','u_dg','u_el','u_fc')
    rows=[]
    for scenario,p in [('nominal',3.),('stress',4.)]:
        row=dict(profile='evening_peak',offset=2496,target_soc=.5,target_h2_kg=0.,scenario=scenario,step_index=2496,load_kw=10.,pv_kw=7.)
        row.update({k:p for k in power});rows.append(row)
    result=compare_scenarios(pd.DataFrame(rows))
    assert len(result)==1 and bool(result.iloc[0].same_realised_load_pv)
    assert result.iloc[0].delta_p_dg_kw==1.
