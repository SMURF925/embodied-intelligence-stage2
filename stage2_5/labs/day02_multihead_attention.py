"""Day 2 lab: multi-head causal self-attention from basic PyTorch pieces."""

import torch
from torch import Tensor, nn

from stage2_5.labs.day01_attention import (
    make_causal_mask,
    scaled_dot_product_attention,
)


class MultiHeadCausalSelfAttention(nn.Module):
    """A small educational multi-head causal self-attention module."""

    def __init__(self, d_model: int, num_heads: int, bias: bool = True) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError("d_model must be positive")
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

    def split_heads(self, x: Tensor) -> Tensor:
        """Convert [batch, seq_len, d_model] to [batch, heads, seq_len, head_dim]."""
        batch, seq_len, _ = x.shape
        x = x.reshape(batch, seq_len, self.num_heads, self.head_dim)
        x = x.transpose(1, 2)
        return x

    def merge_heads(self, x: Tensor) -> Tensor:
        """Convert [batch, heads, seq_len, head_dim] to [batch, seq_len, d_model]."""
        batch, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        x = x.reshape(batch, seq_len, self.d_model)
        return x

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return output [B,N,D] and attention weights [B,H,N,N]."""
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, seq_len, d_model]")
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"expected x.shape[-1] == {self.d_model}, got {x.shape[-1]}"
            )

        query = self.q_proj(x)
        key = self.k_proj(x)
        value = self.v_proj(x)

        query = self.split_heads(query)
        key = self.split_heads(key)
        value = self.split_heads(value)

        if mask is None:
            mask = make_causal_mask(x.shape[1], device=x.device)

        head_output, weights = scaled_dot_product_attention(
            query,
            key,
            value,
            mask,
        )

        merged = self.merge_heads(head_output)
        output = self.out_proj(merged)
        return output, weights


def demo() -> None:
    torch.manual_seed(11)
    x = torch.randn(2, 5, 12)
    attention = MultiHeadCausalSelfAttention(d_model=12, num_heads=3)

    output, weights = attention(x)

    print(f"input shape: {tuple(x.shape)}")
    print(f"num heads: {attention.num_heads}")
    print(f"head dim: {attention.head_dim}")
    print(f"output shape: {tuple(output.shape)}")
    print(f"weights shape: {tuple(weights.shape)}")
    print("row sums:")
    print(weights.sum(dim=-1))
    print("batch 0, last query, head 0:")
    print(weights[0, 0, -1])
    print("batch 0, last query, head 1:")
    print(weights[0, 1, -1])


if __name__ == "__main__":
    demo()
