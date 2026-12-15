import torch

from stage2_5.labs.day01_attention import (
    make_causal_mask,
    scaled_dot_product_attention,
)


def test_causal_mask_values() -> None:
    mask = make_causal_mask(4)
    expected = torch.tensor(
        [
            [True, False, False, False],
            [True, True, False, False],
            [True, True, True, False],
            [True, True, True, True],
        ]
    )
    assert mask.dtype == torch.bool
    assert torch.equal(mask.cpu(), expected)


def test_causal_attention_shapes_and_row_sums() -> None:
    torch.manual_seed(0)
    query = torch.randn(2, 3, 4, 8)
    key = torch.randn(2, 3, 4, 8)
    value = torch.randn(2, 3, 4, 6)
    mask = make_causal_mask(4)

    output, weights = scaled_dot_product_attention(query, key, value, mask)

    assert output.shape == (2, 3, 4, 6)
    assert weights.shape == (2, 3, 4, 4)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 3, 4), atol=1e-6)


def test_future_attention_weights_are_zero() -> None:
    torch.manual_seed(1)
    query = torch.randn(1, 1, 5, 4)
    key = torch.randn(1, 1, 5, 4)
    value = torch.randn(1, 1, 5, 4)
    mask = make_causal_mask(5)

    _, weights = scaled_dot_product_attention(query, key, value, mask)
    forbidden = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)

    assert torch.equal(weights[0, 0][forbidden], torch.zeros(forbidden.sum()))


def test_uniform_scores_average_allowed_values() -> None:
    query = torch.zeros(1, 1, 3, 2)
    key = torch.zeros(1, 1, 3, 2)
    value = torch.tensor([[[[1.0], [3.0], [8.0]]]])
    mask = make_causal_mask(3)

    output, weights = scaled_dot_product_attention(query, key, value, mask)

    expected_output = torch.tensor([[[[1.0], [2.0], [4.0]]]])
    assert torch.allclose(output, expected_output, atol=1e-6)
    assert torch.allclose(weights[0, 0, 1], torch.tensor([0.5, 0.5, 0.0]))


def test_without_mask_can_attend_to_every_key() -> None:
    query = torch.zeros(1, 1, 3, 2)
    key = torch.zeros(1, 1, 3, 2)
    value = torch.tensor([[[[1.0], [3.0], [8.0]]]])

    output, weights = scaled_dot_product_attention(query, key, value)

    expected = torch.full((3,), 1.0 / 3.0)
    assert torch.allclose(weights[0, 0, 0], expected, atol=1e-6)
    assert torch.allclose(output[0, 0, 0], torch.tensor([4.0]), atol=1e-6)
