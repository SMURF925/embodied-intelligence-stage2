"""Numerical warm-up for Day 1. This file contains no homework solution."""

import math

import torch


def main() -> None:
    query = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    key = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    value = torch.tensor([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]])

    scores = query @ key.transpose(-1, -2)
    scaled_scores = scores / math.sqrt(query.shape[-1])
    weights = torch.softmax(scaled_scores, dim=-1)
    output = weights @ value

    print(f"Q shape: {tuple(query.shape)}")
    print(f"K^T shape: {tuple(key.transpose(-1, -2).shape)}")
    print(f"scores shape: {tuple(scores.shape)}")
    print("scores:")
    print(scores)
    print("weights:")
    print(weights)
    print("weight row sums:")
    print(weights.sum(dim=-1))
    print(f"output shape: {tuple(output.shape)}")
    print("output:")
    print(output)


if __name__ == "__main__":
    main()
