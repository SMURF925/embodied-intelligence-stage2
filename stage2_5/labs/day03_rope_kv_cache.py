"""Day 3: build RoPE and KV Cache in six small, testable steps."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from stage2_5.labs.day01_attention import scaled_dot_product_attention
from stage2_5.labs.day02_multihead_attention import MultiHeadCausalSelfAttention


def rotate_half(x: Tensor) -> Tensor:
    """Rotate every adjacent feature pair [x0, x1] into [-x1, x0]."""
    if x.shape[-1] % 2 != 0:
        raise ValueError("the last dimension must be even for RoPE")

    # Step 1 TODO:
    # 1. Slice even-position features:  x[..., 0::2]
    # 2. Slice odd-position features:   x[..., 1::2]
    # 3. Stack [-odd, even] on a new final axis.
    # 4. Flatten the final two axes to restore the original shape.
    even = x[..., 0::2]
    odd = x[..., 1 ::2]

    paired = torch.stack([-odd,even],dim = -1)
    return paired.flatten(-2,-1)



def build_rope_cache(
    max_seq_len: int,
    head_dim: int,
    base: float = 10_000.0,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor]:
    """Return cosine and sine tables, each shaped [max_seq_len, head_dim]."""
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError("head_dim must be a positive even number")

    # Step 2 TODO. Build these shapes in order:
    # pair_index:    [head_dim / 2]
    # inv_frequency: [head_dim / 2]
    # positions:     [max_seq_len]
    # angles:        [max_seq_len, head_dim / 2]
    # repeated:      [max_seq_len, head_dim]
    # Return cos(repeated), sin(repeated).
    pair_index = torch.arange(head_dim//2,device = device,dtype = dtype)
    positions = torch.arange(max_seq_len,device= device,dtype=dtype)

    inv_frequency = base**(-2*pair_index/head_dim)

    angle = positions[:,None]*inv_frequency[None,:]

    repeated = torch.repeat_interleave(
        angle,
        repeats=2,
        dim=-1
    )
    return torch.cos(repeated),torch.sin(repeated)




def apply_rope(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    positions: Tensor,
) -> Tensor:
    """Apply RoPE to x [B,H,N,D] at absolute positions [N]."""
    if x.ndim != 4:
        raise ValueError("x must have shape [batch, heads, seq_len, head_dim]")
    if positions.ndim != 1 or positions.shape[0] != x.shape[-2]:
        raise ValueError("positions must have shape [seq_len]")

    # Step 3 TODO:
    # 1. Select cos/sin rows at positions: [N,D].
    # 2. Add batch/head axes: [1,1,N,D].
    # 3. Return x * cos + rotate_half(x) * sin.
    selected_cos = cos[positions]
    selected_sin = sin[positions]

    selected_cos = selected_cos[None,None,:,:]
    selected_sin = selected_sin[None,None,:,:]

    return x*selected_cos + rotate_half(x)*selected_sin


@dataclass
class KVCache:
    """Keys and values already computed for earlier positions."""

    key: Tensor
    value: Tensor

    @property
    def seq_len(self) -> int:
        """Read the token count from the key tensor's second-to-last axis."""
        return self.key.shape[-2]


def append_kv_cache(
    cache: KVCache | None,
    new_key: Tensor,
    new_value: Tensor,
) -> KVCache:
    """Append new [B,H,N_new,D] key/value tensors to an optional cache."""
    if new_key.shape != new_value.shape:
        raise ValueError("new_key and new_value must have the same shape")

    # Step 4 TODO:
    # - With no old cache, return KVCache(key=new_key, value=new_value).
    # - Otherwise cat old/new key and value along the token axis (-2).
    # KVCache accepts only key and value; seq_len is a computed property.
    if cache is None:
        return KVCache(
        key=new_key,
        value=new_value ,
        )

    combined_key = torch.cat(
    [cache.key, new_key],
    dim=-2,
    )

    combined_value = torch.cat(
    [cache.value, new_value],
    dim=-2,
    )

    return KVCache(
    key=combined_key,
    value=combined_value,
    )


def make_cached_causal_mask(
    new_len: int,
    past_len: int,
    device: torch.device | None = None,
) -> Tensor:
    """Return [N_new,N_total] bool mask; True means the key is visible."""
    if new_len <= 0 or past_len < 0:
        raise ValueError("new_len must be positive and past_len non-negative")

    # Step 5 TODO:
    # query positions: past_len ... past_len + new_len - 1, shape [N_new,1]
    # key positions:   0 ... past_len + new_len - 1, shape [1,N_total]
    # A key is visible exactly when key_position <= query_position.
    query_positions = torch.arange(
    past_len,
    new_len+past_len,
    device=device,
    )[:, None]

    key_positions = torch.arange(
       past_len+new_len,
       device=device,
    )[None, :]

    return key_positions <= query_positions


class RoPECachedSelfAttention(MultiHeadCausalSelfAttention):
    """Day 2 attention extended with RoPE and an append-only KV cache."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        bias: bool = True,
        rope_base: float = 10_000.0,
    ) -> None:
        super().__init__(d_model=d_model, num_heads=num_heads, bias=bias)
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        self.rope_base = rope_base

    def forward(
        self,
        x: Tensor,
        cache: KVCache | None = None,
    ) -> tuple[Tensor, Tensor, KVCache]:
        """Return output, attention weights, and cache including new tokens."""
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, seq_len, d_model]")
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"expected x.shape[-1] == {self.d_model}, got {x.shape[-1]}"
            )

        # Step 6 TODO. Assemble already-practised pieces in this order:
        # 1. Project Q/K/V and use self.split_heads: [B,H,N_new,D_h].
        query = self.split_heads(self.q_proj(x))
        key = self.split_heads(self.k_proj(x))
        value = self.split_heads(self.v_proj(x))
        # 2. past_len is 0 or cache.seq_len; build absolute positions [N_new].
        if cache is None:
            past_seq = 0
        else :
            past_seq = cache.seq_len

        positions = torch.arange(
            past_seq,
            past_seq + x.shape[1],
            device = x.device

        )


        # 3. Build cos/sin through total_len and apply RoPE to new Q/K.
        cos,sin = build_rope_cache(past_seq+x.shape[1],self.head_dim,device=x.device,dtype = x.dtype)


        rotated_query = apply_rope(query,cos,sin,positions)
        rotated_key = apply_rope(key,cos,sin,positions)

        # 4. Append only the new K/V with append_kv_cache.
        cache = append_kv_cache(cache,rotated_key,value)
        # 5. Build [N_new,N_total] mask with make_cached_causal_mask.
        mask = make_cached_causal_mask(x.shape[1],past_seq,device=x.device)
        # 6. Call scaled_dot_product_attention with all cached K/V.
        output , weight = scaled_dot_product_attention(rotated_query,cache.key,cache.value,mask)
        # 7. self.merge_heads, self.out_proj, then return output/weights/cache.
        merged = self.merge_heads(output)
        projected_output = self.out_proj(merged)

        return projected_output,weight,cache


def demo() -> None:
    torch.manual_seed(17)
    x = torch.randn(2, 6, 16)
    attention = RoPECachedSelfAttention(d_model=16, num_heads=4)
    attention.eval()

    with torch.no_grad():
        full_output, full_weights, full_cache = attention(x)

        cache = None
        cached_parts = []
        cache_lengths = []
        for position in range(x.shape[1]):
            part, _, cache = attention(x[:, position : position + 1], cache)
            cached_parts.append(part)
            cache_lengths.append(cache.seq_len)
        cached_output = torch.cat(cached_parts, dim=1)

    print("full output shape:", tuple(full_output.shape))
    print("full weights shape:", tuple(full_weights.shape))
    print("full cache key shape:", tuple(full_cache.key.shape))
    print("tokenwise cache lengths:", cache_lengths)
    print("full vs cached maximum error:", float((full_output - cached_output).abs().max()))


if __name__ == "__main__":
    demo()
