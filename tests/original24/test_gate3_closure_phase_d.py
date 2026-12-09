import pytest
from src.experiments.gate3_closure_phase_d import action_deltas, action_from_trace, first_step_discrepancy, run


def test_action_deltas_zero():
    a={k:0 for k in ('p_bat_ch_kw','p_bat_dis_kw','p_el_kw','p_fc_kw','p_dg_kw','u_el','u_fc','u_dg')}
    assert max(abs(v) for v in action_deltas(a,a).values())==0


def test_action_deltas_direction():
    a={k:0 for k in ('p_bat_ch_kw','p_bat_dis_kw','p_el_kw','p_fc_kw','p_dg_kw','u_el','u_fc','u_dg')}
    b=dict(a,p_dg_kw=12,u_dg=1)
    assert action_deltas(a,b)['p_dg_kw']==12
    assert action_deltas(b,a)['u_dg']==-1


def test_trace_action_mapping():
    row={f'{k}_requested_kw':float(i) for i,k in enumerate(('p_bat_ch','p_bat_dis','p_el','p_fc','p_dg'))}
    row.update(u_el=1,u_fc=0,u_dg=1)
    assert action_from_trace(row)['p_dg_kw']==4.
    assert action_from_trace(row)['u_fc']==0


def test_invalid_decision_rejected(tmp_path):
    with pytest.raises(ValueError,match='Invalid'):
        run(offset=2496,hours=24,decision_step=2520,out=tmp_path)


def test_missing_source_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        run(source=tmp_path/'missing',out=tmp_path)
