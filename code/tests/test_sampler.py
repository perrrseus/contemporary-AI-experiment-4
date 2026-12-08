import copy

import pytest
import torch

from sampler import StatefulBatchSampler


def test_epoch_order_covers_data_and_does_not_use_global_rng():
    torch.manual_seed(77)
    before = torch.get_rng_state().clone()
    sampler = StatefulBatchSampler(11, 4, 42)
    batches = list(sampler.remaining_batches())
    assert [len(batch) for batch in batches] == [4, 4, 3]
    assert sorted(sum(batches, [])) == list(range(11))
    assert sampler.next_batch == 0
    assert torch.equal(before, torch.get_rng_state())
    assert batches == list(StatefulBatchSampler(11, 4, 42))
    old = sampler.permutation[:]
    sampler.start_epoch(2)
    assert sampler.permutation != old
    assert torch.equal(before, torch.get_rng_state())


def test_resume_from_next_batch_without_replaying_samples():
    sampler = StatefulBatchSampler(11, 4, 42)
    all_batches = list(sampler)
    sampler.advance()
    restored = StatefulBatchSampler(11, 4, 42)
    restored.load_state_dict(sampler.state_dict())
    assert restored.epoch == 1
    assert restored.next_batch == 1
    assert list(restored) == all_batches[1:]
    restored.advance()
    restored.advance()
    assert list(restored) == []
    with pytest.raises(RuntimeError, match="past the end"):
        restored.advance()


@pytest.mark.parametrize("field,value", [
    ("size", 12), ("batch_size", 3), ("seed", 43),
    ("epoch", 0), ("next_batch", 4), ("permutation", [0] * 11),
    ("permutation", list(range(10))), ("version", 0),
])
def test_invalid_sampler_state_rejected_atomically(field, value):
    sampler = StatefulBatchSampler(11, 4, 42)
    original = sampler.state_dict()
    invalid = copy.deepcopy(original)
    invalid[field] = value
    with pytest.raises(ValueError):
        sampler.load_state_dict(invalid)
    assert sampler.state_dict() == original


@pytest.mark.parametrize("args", [(0, 4, 42), (2, 0, 42), (2, 4, -1), (True, 4, 42)])
def test_invalid_sampler_construction(args):
    with pytest.raises(ValueError):
        StatefulBatchSampler(*args)
