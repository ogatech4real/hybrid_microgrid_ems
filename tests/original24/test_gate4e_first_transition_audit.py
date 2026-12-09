import pytest
from src.experiments import gate4e_first_transition_audit as diagnostic


def test_reject_invalid_time_limit():
    with pytest.raises(ValueError):
        diagnostic.audit(time_limit=0)


def test_immutable_scope():
    assert diagnostic.g4d.POLICIES == ('deterministic','fixed_2kg','adaptive_release')
    assert diagnostic.g4d.MARGIN_KW == 0.0001
