"""Day 2.5: small PyTorch tensor API examples before RoPE/KV Cache."""

from __future__ import annotations

import torch
from torch import Tensor


def demo_cat_and_stack() -> None:
    """Complete examples: run these before attempting the exercises."""
    a = torch.tensor([[1, 2], [3, 4]])
    b = torch.tensor([[5], [6]])
    joined = torch.cat([a, b], dim=1)

    left = torch.tensor([1, 2, 3])
    right = torch.tensor([4, 5, 6])
    stacked = torch.stack([left, right], dim=0)

    print("cat:  ", tuple(a.shape), "+", tuple(b.shape), "->", tuple(joined.shape))
    print("stack:", tuple(left.shape), "and", tuple(right.shape), "->", tuple(stacked.shape))


def demo_reshape_permute_and_broadcast() -> None:
    """Complete examples of the shape operations used by multi-head attention."""
    flat = torch.arange(24)
    reshaped = flat.reshape(2, 3, 4)

    x = torch.randn(2, 5, 3, 4)  # [B,N,H,D]
    heads_first = x.permute(0, 2, 1, 3)  # [B,H,N,D]

    table = torch.randn(5, 4)  # [N,D]
    broadcast_table = table[None, None, :, :]  # [1,1,N,D]
    multiplied = heads_first * broadcast_table

    print("reshape:", tuple(flat.shape), "->", tuple(reshaped.shape))
    print("permute:", tuple(x.shape), "->", tuple(heads_first.shape))
    print(
        "broadcast:",
        tuple(heads_first.shape),
        "*",
        tuple(broadcast_table.shape),
        "->",
        tuple(multiplied.shape),
    )


def split_even_odd(x: Tensor) -> tuple[Tensor, Tensor]:
    """Return features 0,2,4... and 1,3,5... from the final axis."""
    if x.shape[-1] % 2 != 0:
        raise ValueError("the final dimension must be even")
    # TODO: use x[..., start::step] twice. Expected shape: [..., D/2].
    even = x[..., 0::2]
    odd =x [...,1::2]
    return even, odd


def interleave_pairs(first: Tensor, second: Tensor) -> Tensor:
    """Interleave two [..., D/2] tensors into one [..., D] tensor."""
    if first.shape != second.shape:
        raise ValueError("first and second must have the same shape")
    # Worked analogy:
    # torch.stack([first, second], dim=-1) creates [..., D/2, 2].
    # TODO: stack first/second, then flatten only the final two axes.
    paired = torch.stack([first, second], dim = -1)
    paired = paired.flatten(-2,-1)
    return paired




def append_kv_cache(old: Tensor | None, new: Tensor) -> Tensor:
    """Append new [B,H,N_new,D] values on the token axis (-2)."""
    if old is None:
        return new
    if old.shape[:-2] != new.shape[:-2] or old.shape[-1] != new.shape[-1]:
        raise ValueError("old and new cache shapes are incompatible")
    # Worked analogy: torch.cat([a, b], dim=1) joins columns of 2-D tensors.
    # TODO: concatenate old and new along the token axis.
    return torch.cat([old,new], dim = -2)



def cached_causal_mask(new_len: int, past_len: int) -> Tensor:
    """Return [new_len,total_len], where True means the key is visible."""
    if new_len <= 0 or past_len < 0:
        raise ValueError("new_len must be positive and past_len non-negative")

    # Complete first half: absolute positions of new queries and all keys.
    query_positions = torch.arange(past_len, past_len + new_len)  # [N_new]
    key_positions = torch.arange(past_len + new_len)  # [N_total]

    # TODO: compare [1,N_total] keys with [N_new,1] queries using broadcasting.
    # A key is visible exactly when key_position <= query_position.
    return key_positions[None,:] <= query_positions[:,None]


def main() -> None:
    print("=== Complete examples ===")
    demo_cat_and_stack()
    demo_reshape_permute_and_broadcast()

    print("\n=== Your exercises ===")
    try:
        x = torch.arange(8).reshape(1, 8)
        even, odd = split_even_odd(x)
        print("even:", even)
        print("odd:", odd)
        print("interleaved:", interleave_pairs(even, odd))

        old = torch.randn(1, 2, 3, 4)
        new = torch.randn(1, 2, 1, 4)
        print("cache shape:", tuple(append_kv_cache(old, new).shape))
        print("cached causal mask:\n", cached_causal_mask(new_len=2, past_len=3))
    except NotImplementedError:
        print("The complete examples ran successfully.")
        print("Now finish one short TODO at a time and run its pytest test.")


if __name__ == "__main__":
    main()
