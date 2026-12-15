import pytest
import torch

from stage2_5.labs.day03_rope_kv_cache import (
    KVCache,
    RoPECachedSelfAttention,
    append_kv_cache,
    apply_rope,
    build_rope_cache,
    make_cached_causal_mask,
    rotate_half,
)


def test_rejects_odd_head_dimension() -> None:
    with pytest.raises(ValueError, match="head_dim must be even"):
        RoPECachedSelfAttention(d_model=6, num_heads=2)


def test_rotate_half_known_values() -> None:
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    expected = torch.tensor([-2.0, 1.0, -4.0, 3.0])

    assert torch.equal(rotate_half(x), expected)


def test_rope_cache_shapes_and_position_zero() -> None:
    cos, sin = build_rope_cache(max_seq_len=5, head_dim=8)

    assert cos.shape == (5, 8)
    assert sin.shape == (5, 8)
    assert torch.equal(cos[0], torch.ones(8))
    assert torch.equal(sin[0], torch.zeros(8))


def test_apply_rope_known_first_frequency() -> None:
    x = torch.zeros(1, 1, 1, 4)
    x[..., 0] = 1.0
    cos, sin = build_rope_cache(max_seq_len=2, head_dim=4)

    rotated = apply_rope(x, cos, sin, torch.tensor([1]))

    expected = torch.tensor([torch.cos(torch.tensor(1.0)), torch.sin(torch.tensor(1.0))])
    assert torch.allclose(rotated[0, 0, 0, :2], expected, atol=1e-6)


def test_rope_preserves_pair_norms() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, 5, 8)
    cos, sin = build_rope_cache(max_seq_len=5, head_dim=8)
    positions = torch.arange(5)

    rotated = apply_rope(x, cos, sin, positions)
    before = x.reshape(2, 3, 5, 4, 2).norm(dim=-1)
    after = rotated.reshape(2, 3, 5, 4, 2).norm(dim=-1)

    assert torch.allclose(before, after, atol=1e-5)


def test_append_kv_cache_initializes_and_grows() -> None:
    first_key = torch.zeros(1, 2, 3, 4)
    first_value = torch.ones(1, 2, 3, 4)
    cache = append_kv_cache(None, first_key, first_value)
    assert isinstance(cache, KVCache)
    assert cache.seq_len == 3

    next_key = torch.full((1, 2, 1, 4), 2.0)
    next_value = torch.full((1, 2, 1, 4), 3.0)
    grown = append_kv_cache(cache, next_key, next_value)
    assert grown.key.shape == grown.value.shape == (1, 2, 4, 4)
    assert torch.equal(grown.key[..., :3, :], first_key)
    assert torch.equal(grown.key[..., 3:, :], next_key)


def test_cached_causal_mask_uses_absolute_positions() -> None:
    mask = make_cached_causal_mask(new_len=2, past_len=2)
    expected = torch.tensor(
        [
            [True, True, True, False],
            [True, True, True, True],
        ]
    )
    assert torch.equal(mask, expected)


def test_prefill_shapes_and_cache() -> None:
    torch.manual_seed(1)
    module = RoPECachedSelfAttention(d_model=16, num_heads=4)
    x = torch.randn(2, 5, 16)

    output, weights, cache = module(x)

    assert output.shape == (2, 5, 16)
    assert weights.shape == (2, 4, 5, 5)
    assert cache.key.shape == (2, 4, 5, 4)
    assert cache.value.shape == (2, 4, 5, 4)


def test_full_forward_matches_tokenwise_cached_decode() -> None:
    torch.manual_seed(2)
    module = RoPECachedSelfAttention(d_model=16, num_heads=4)
    module.eval()
    x = torch.randn(2, 6, 16)

    with torch.no_grad():
        full_output, _, _ = module(x)
        cache = None
        parts = []
        for position in range(x.shape[1]):
            output, _, cache = module(x[:, position : position + 1], cache)
            parts.append(output)
        cached_output = torch.cat(parts, dim=1)

    assert torch.allclose(full_output, cached_output, atol=1e-5)


def test_final_tokenwise_cache_matches_prefill_cache() -> None:
    torch.manual_seed(3)
    module = RoPECachedSelfAttention(d_model=8, num_heads=2)
    module.eval()
    x = torch.randn(1, 5, 8)

    with torch.no_grad():
        _, _, prefill_cache = module(x)
        tokenwise_cache = None
        for position in range(x.shape[1]):
            _, _, tokenwise_cache = module(
                x[:, position : position + 1],
                tokenwise_cache,
            )

    assert torch.allclose(prefill_cache.key, tokenwise_cache.key, atol=1e-6)
    assert torch.allclose(prefill_cache.value, tokenwise_cache.value, atol=1e-6)


def test_cache_grows_one_token_at_a_time() -> None:
    torch.manual_seed(4)
    module = RoPECachedSelfAttention(d_model=8, num_heads=2)
    x = torch.randn(2, 4, 8)
    cache = None

    for position in range(x.shape[1]):
        _, weights, cache = module(x[:, position : position + 1], cache)
        assert cache.seq_len == position + 1
        assert weights.shape == (2, 2, 1, position + 1)


def test_prefill_attention_is_causal() -> None:
    torch.manual_seed(5)
    module = RoPECachedSelfAttention(d_model=8, num_heads=2)
    x = torch.randn(2, 5, 8)

    _, weights, _ = module(x)
    forbidden = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
    forbidden_values = weights[..., forbidden]

    assert torch.equal(forbidden_values, torch.zeros_like(forbidden_values))
