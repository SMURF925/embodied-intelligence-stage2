import pytest
import torch

from stage2_5.labs.day02_5_tensor_api import (
    append_kv_cache,
    cached_causal_mask,
    interleave_pairs,
    split_even_odd,
)


def test_split_even_odd_values_and_shapes() -> None:
    x = torch.tensor([[0, 1, 2, 3, 4, 5]])
    even, odd = split_even_odd(x)
    assert even.shape == odd.shape == (1, 3)
    assert torch.equal(even, torch.tensor([[0, 2, 4]]))
    assert torch.equal(odd, torch.tensor([[1, 3, 5]]))


def test_split_even_odd_rejects_odd_width() -> None:
    with pytest.raises(ValueError, match="even"):
        split_even_odd(torch.zeros(2, 5))


def test_interleave_pairs_reverses_split() -> None:
    original = torch.arange(24).reshape(2, 3, 4)
    even, odd = original[..., 0::2], original[..., 1::2]
    assert torch.equal(interleave_pairs(even, odd), original)


def test_append_cache_without_old_values() -> None:
    new = torch.randn(2, 3, 1, 4)
    assert append_kv_cache(None, new) is new


def test_append_cache_uses_token_axis() -> None:
    old = torch.zeros(2, 3, 4, 5)
    new = torch.ones(2, 3, 2, 5)
    combined = append_kv_cache(old, new)
    assert combined.shape == (2, 3, 6, 5)
    assert torch.equal(combined[..., :4, :], old)
    assert torch.equal(combined[..., 4:, :], new)


def test_cached_causal_mask_without_past() -> None:
    expected = torch.tensor(
        [[True, False, False], [True, True, False], [True, True, True]]
    )
    assert torch.equal(cached_causal_mask(new_len=3, past_len=0), expected)


def test_cached_causal_mask_with_past() -> None:
    expected = torch.tensor(
        [
            [True, True, True, False],
            [True, True, True, True],
        ]
    )
    assert torch.equal(cached_causal_mask(new_len=2, past_len=2), expected)
