"""Day 3 warm-up: a 2D rotation and KV-cache work counting."""

import math

import torch


def main() -> None:
    vector = torch.tensor([1.0, 0.0])
    angle = math.pi / 2
    cos_value = math.cos(angle)
    sin_value = math.sin(angle)
    rotated = torch.tensor(
        [
            vector[0] * cos_value - vector[1] * sin_value,
            vector[0] * sin_value + vector[1] * cos_value,
        ]
    )

    sequence_length = 5
    tokens_without_cache = sum(range(1, sequence_length + 1))
    tokens_with_cache = sequence_length

    print("vector:", vector)
    print("rotation angle (degrees):", 90)
    print("rotated vector:", rotated)
    print("norm before:", vector.norm().item())
    print("norm after:", rotated.norm().item())
    print("sequence length:", sequence_length)
    print("token projections without cache:", tokens_without_cache)
    print("token projections with cache:", tokens_with_cache)
    print("next RoPE position when cache length is 5:", 5)


if __name__ == "__main__":
    main()
