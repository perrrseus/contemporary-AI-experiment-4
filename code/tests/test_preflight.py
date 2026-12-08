"""Instantiate parameters only; no optimizer or training data."""
import pytest
from preflight import count_models


def test_actual_parameter_gate_rejects_oversized_custom_base():
    oversized = {'type':'gru', 'embedding_dim':256, 'hidden_dim':1024, 'num_layers':1, 'dropout':.2}
    with pytest.raises(ValueError, match='exceeds 10%'):
        count_models(32, 32, {'gru': oversized})


def test_parameter_gate_uses_current_config():
    counts, delta = count_models(32, 32)
    assert delta < .1
    assert counts['transformer']['total'] - counts['gru']['total'] == 140032
    assert counts['gru_attention']['total'] - counts['gru']['total'] == 131072
