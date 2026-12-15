"""Day 2 warm-up: inspect head split and merge with known values."""

import torch


def main() -> None:
    batch, seq_len, d_model, num_heads = 1, 3, 8, 2
    head_dim = d_model // num_heads
    x = torch.arange(batch * seq_len * d_model).reshape(
        batch,
        seq_len,
        d_model,
    )

    split = x.reshape(batch, seq_len, num_heads, head_dim).transpose(1, 2)
    merged = split.transpose(1, 2).contiguous().reshape(batch, seq_len, d_model)

    print(f"x shape: {tuple(x.shape)}")
    print(x)
    print(f"split shape: {tuple(split.shape)}")
    print(split)
    print("token 0, head 0:", split[0, 0, 0])
    print("token 0, head 1:", split[0, 1, 0])
    print(f"merged shape: {tuple(merged.shape)}")
    print("merged equals x:", torch.equal(merged, x))


if __name__ == "__main__":
    main()
