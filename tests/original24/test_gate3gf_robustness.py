import numpy as np
import pytest
from src.experiments.gate3gf_robustness import parse_offsets,biased_forecast,evaluate


def test_offsets():
    assert parse_offsets('2496,3500')==(2496,3500)
    with pytest.raises(ValueError):parse_offsets('10,10')


def test_present_lead_preserved():
    from src.experiments.gate3b_predictive import causal_forecast
    signal=np.arange(100,dtype=float)
    a=biased_forecast(causal_forecast,signal,48,3,1.2)
    b=causal_forecast(signal,48,3)
    assert a[0]==b[0] and np.allclose(a[1:],1.2*b[1:])


def test_bad_forecast_bias():
    from src.experiments.gate3b_predictive import causal_forecast
    with pytest.raises(ValueError):biased_forecast(causal_forecast,np.ones(100),48,2,-1)


def test_empty_grid(tmp_path):
    with pytest.raises(ValueError):evaluate(offsets=(),out=tmp_path)


def test_reject_out_of_data_window(tmp_path):
    with pytest.raises(ValueError):evaluate(offsets=(999999,),out=tmp_path)
