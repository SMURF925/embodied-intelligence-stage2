import pytest
import torch

from stage2_5.labs.day01_attention import (
    make_causal_mask,
    scaled_dot_product_attention,
)
from stage2_5.labs.day02_multihead_attention import (
    MultiHeadCausalSelfAttention,
)


def test_rejects_invalid_head_count() -> None:
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadCausalSelfAttention(d_model=10, num_heads=3)


def test_split_heads_shape_and_values() -> None:
    module = MultiHeadCausalSelfAttention(d_model=8, num_heads=2)
    x = torch.arange(2 * 3 * 8).reshape(2, 3, 8)

    split = module.split_heads(x)
    expected = x.reshape(2, 3, 2, 4).transpose(1, 2)

    assert split.shape == (2, 2, 3, 4)
    assert torch.equal(split, expected)


def test_merge_heads_reverses_split() -> None:
    module = MultiHeadCausalSelfAttention(d_model=12, num_heads=3)
    x = torch.randn(2, 5, 12)

    recovered = module.merge_heads(module.split_heads(x))

    assert recovered.shape == x.shape
    assert torch.equal(recovered, x)


def test_forward_shapes_and_row_sums() -> None:
    torch.manual_seed(0)
    module = MultiHeadCausalSelfAttention(d_model=12, num_heads=3)
    x = torch.randn(2, 5, 12)

    output, weights = module(x)

    assert output.shape == (2, 5, 12)
    assert weights.shape == (2, 3, 5, 5)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 3, 5), atol=1e-6)


def test_all_heads_respect_causal_mask() -> None:
    torch.manual_seed(1)
    module = MultiHeadCausalSelfAttention(d_model=8, num_heads=2)
    x = torch.randn(3, 4, 8)

    _, weights = module(x)
    forbidden = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    forbidden_values = weights[..., forbidden]

    assert torch.equal(forbidden_values, torch.zeros_like(forbidden_values))


def test_projection_parameters_receive_gradients() -> None:
    torch.manual_seed(2)
    module = MultiHeadCausalSelfAttention(d_model=8, num_heads=2)
    x = torch.randn(2, 4, 8)

    output, _ = module(x)
    output.square().mean().backward()

    for projection in (
        module.q_proj,
        module.k_proj,
        module.v_proj,
        module.out_proj,
    ):
        assert projection.weight.grad is not None
        assert torch.isfinite(projection.weight.grad).all()


def test_one_head_matches_day01_reference() -> None:
    torch.manual_seed(3)
    module = MultiHeadCausalSelfAttention(d_model=6, num_heads=1)
    x = torch.randn(2, 4, 6)

    output, weights = module(x)

    query = module.q_proj(x).unsqueeze(1)
    key = module.k_proj(x).unsqueeze(1)
    value = module.v_proj(x).unsqueeze(1)
    mask = make_causal_mask(x.shape[1], device=x.device)
    reference, reference_weights = scaled_dot_product_attention(
        query,
        key,
        value,
        mask,
    )
    reference = module.out_proj(reference.squeeze(1))

    assert torch.allclose(output, reference, atol=1e-6)
    assert torch.allclose(weights, reference_weights, atol=1e-6)
