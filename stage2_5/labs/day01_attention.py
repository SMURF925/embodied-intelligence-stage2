"""Day 1 lab: causal mask and scaled dot-product attention."""

import math

import torch
from torch import Tensor


def make_causal_mask(seq_len: int, device: torch.device | None = None) -> Tensor:
    """Return a [seq_len, seq_len] bool mask; True means attention is allowed."""
    full_mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
    causal_mask = torch.tril(full_mask)
    return causal_mask


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute attention without using PyTorch's built-in SDPA helper.

    Expected shapes:
        query: [..., n_query, d_key]
        key:   [..., n_key, d_key]
        value: [..., n_key, d_value]
        mask:  broadcastable to [..., n_query, n_key]
    """
    scores = query @ key.transpose(-2, -1)
    scores = scores / math.sqrt(query.shape[-1])

    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    output = weights @ value

    return output, weights


def demo() -> None:
    torch.manual_seed(7)
    batch, heads, seq_len, d_key = 1, 2, 4, 8
    query = torch.randn(batch, heads, seq_len, d_key)
    key = torch.randn(batch, heads, seq_len, d_key)
    value = torch.randn(batch, heads, seq_len, d_key)
    mask = make_causal_mask(seq_len)

    output, weights = scaled_dot_product_attention(query, key, value, mask)

    print("causal mask:")
    print(mask)
    print(f"output shape: {tuple(output.shape)}")
    print(f"weights shape: {tuple(weights.shape)}")
    print("row sums:")
    print(weights.sum(dim=-1))
    print("first query weights:")
    print(weights[0, 0, 0])
    print(f"scale used: 1/sqrt({d_key}) = {1 / math.sqrt(d_key):.6f}")

    # Experiment 1: compare scaled and unscaled scores for the last query.
    raw_scores = query @ key.transpose(-2, -1)
    unscaled_scores = raw_scores.masked_fill(~mask, float("-inf"))
    unscaled_weights = torch.softmax(unscaled_scores, dim=-1)
    scaled_last_query = weights[0, 0, -1]
    unscaled_last_query = unscaled_weights[0, 0, -1]

    print("experiment 1 - remove scaling:")
    print("scaled last-query weights:")
    print(scaled_last_query)
    print("unscaled last-query weights:")
    print(unscaled_last_query)
    print(f"scaled maximum weight: {scaled_last_query.max().item():.6f}")
    print(f"unscaled maximum weight: {unscaled_last_query.max().item():.6f}")

    # Experiment 3: keep Q and K fixed and change only V.
    changed_value = value.clone()
    changed_value[..., 0, :] += 10.0
    changed_output, changed_weights = scaled_dot_product_attention(
        query,
        key,
        changed_value,
        mask,
    )

    print("experiment 3 - change only V:")
    print(f"weights unchanged: {torch.allclose(weights, changed_weights)}")
    print(f"output unchanged: {torch.allclose(output, changed_output)}")
    print(
        "maximum weight difference:",
        (weights - changed_weights).abs().max().item(),
    )
    print(
        "maximum output difference:",
        (output - changed_output).abs().max().item(),
    )


if __name__ == "__main__":
    demo()
