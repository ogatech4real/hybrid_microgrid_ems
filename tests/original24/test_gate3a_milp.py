import math
import pytest
from src.controllers.milp_deterministic import optimize
from src.experiments.common import build
from src.sim.microgrid_simulator import step


def plant(pv=0,battery=100,hydrogen=0, diesel=150,initial_h2=0):
    cfg={'project':{'timestep_minutes':60},
      'battery':dict(e_kwh=battery,p_kw=50.,soc_min=.2,soc_max=.9,eta_ch=.95,eta_dis=.95,soc_init=.5),
      'hydrogen':dict(lhv_kwh_per_kg=33.33,tank_kg=hydrogen,tank_init_kg=initial_h2),
      'electrolyzer':dict(p_kw_max=30. if hydrogen else 0.,p_kw_min=5. if hydrogen else 0.,ramp_kw_per_step=15.,eta=.65,aux_alpha_kw_per_kgph=.5,aux_beta_kw=1.,start_penalty=.05,ramp_penalty=.002),
      'fuelcell':dict(p_kw_max=30. if hydrogen else 0.,p_kw_min=5. if hydrogen else 0.,ramp_kw_per_step=15.,eta=.55,start_penalty=.05,ramp_penalty=.002),
      'diesel':dict(p_kw_max=diesel,p_kw_min=20. if diesel else 0.,min_up_steps=2,min_down_steps=2,fuel_phi0_lph=3.,fuel_phi1_lph_per_kw=.22)}
    return build(cfg)


def check(prm,st,loads,pv):
    sol=optimize(st,loads,pv,prm)
    ns,ledger=step(st,loads[0],pv[0],sol.action,prm)
    assert sol.status=='optimal'
    assert abs(ledger['p_unserved_kw']-sol.planned[0]['predicted_unserved_kw'])<1e-5
    assert abs(ledger['soc']-sol.planned[0]['planned_soc'])<1e-5
    assert abs(ledger['h2_kg']-sol.planned[0]['planned_h2_kg'])<1e-5
    assert abs(ledger['p_balance_error_kw'])<1e-7
    return sol,ledger


def test_diesel_supplies_load():
    prm,st=plant();sol,ledger=check(prm,st,[70,80,90],[0,0,0]);assert ledger['p_unserved_kw']<1e-5


def test_diesel_free_sheds_when_no_energy():
    prm,st=plant(diesel=0)
    sol,ledger=check(prm,st,[120,120,120],[0,0,0]);assert sol.primary_unserved_kwh>100


def test_renewable_energy_can_charge_storage():
    prm,st=plant(diesel=0)
    sol,ledger=check(prm,st,[5,40,40],[100,0,0]);assert ledger['p_bat_ch_kw']>0


def test_hydrogen_first_step_independent_replay():
    prm,st=plant(hydrogen=10,initial_h2=5)
    check(prm,st,[100,100,100,100],[10,10,10,10])


def test_diesel_min_down_respected():
    prm,st=plant();st.dg.down_count=0
    sol,ledger=check(prm,st,[100,100,100],[0,0,0]);assert ledger['u_dg']==0


def test_bad_forecast_rejected():
    prm,st=plant()
    with pytest.raises(ValueError): optimize(st,[1,float('nan')],[2,2],prm)
    with pytest.raises(ValueError): optimize(st,[1,2],[1],prm)


def test_no_fuel_when_renewables_meet_load():
    prm,st=plant();sol,ledger=check(prm,st,[10,10],[100,100]);assert ledger['diesel_fuel_l']<1e-5
