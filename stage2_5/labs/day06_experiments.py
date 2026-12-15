"""Day 6 observation experiments: clipping, accumulation, autocast, and scale."""

import copy
import time

import torch
from torch import nn

from stage2_5.labs.day05_tiny_gpt import GPTConfig, TinyGPT
from stage2_5.labs.day06_training_engineering import (
    accumulated_mse_step,
    global_grad_norm,
)


def max_parameter_difference(first: nn.Module, second: nn.Module) -> float:
    return max(
        (left - right).abs().max().item()
        for left, right in zip(first.parameters(), second.parameters())
    )


def clipping_experiment() -> None:
    torch.manual_seed(61)
    base_model = nn.Linear(3, 2)
    unclipped_model = copy.deepcopy(base_model)
    clipped_model = copy.deepcopy(base_model)
    inputs = torch.randn(4, 3) * 1000
    targets = torch.randn(4, 2) * 1000

    unclipped_metrics = accumulated_mse_step(
        unclipped_model,
        torch.optim.SGD(unclipped_model.parameters(), lr=0.1),
        [(inputs, targets)],
    )
    clipped_metrics = accumulated_mse_step(
        clipped_model,
        torch.optim.SGD(clipped_model.parameters(), lr=0.1),
        [(inputs, targets)],
        max_grad_norm=0.5,
    )

    print("\nA. gradient clipping")
    print("unclipped:", unclipped_metrics)
    print("clipped:  ", clipped_metrics)


def accumulation_experiment() -> None:
    torch.manual_seed(67)
    full_model = nn.Linear(3, 2)
    accumulated_model = copy.deepcopy(full_model)
    inputs = torch.randn(8, 3)
    targets = torch.randn(8, 2)

    full_optimizer = torch.optim.SGD(full_model.parameters(), lr=0.1)
    full_optimizer.zero_grad()
    full_loss = nn.functional.mse_loss(full_model(inputs), targets)
    full_loss.backward()
    full_grad_norm = global_grad_norm(full_model.parameters()).item()
    full_optimizer.step()

    accumulated_metrics = accumulated_mse_step(
        accumulated_model,
        torch.optim.SGD(accumulated_model.parameters(), lr=0.1),
        [(inputs[:4], targets[:4]), (inputs[4:], targets[4:])],
    )

    print("\nB. full batch vs accumulation")
    print(f"full batch loss:       {full_loss.item():.8f}")
    print(f"accumulated loss:      {accumulated_metrics['loss']:.8f}")
    print(f"full batch grad norm:  {full_grad_norm:.8f}")
    print(
        "accumulated grad norm:",
        f"{accumulated_metrics['grad_norm_before_clip']:.8f}",
    )
    print(f"max parameter diff:    {max_parameter_difference(full_model, accumulated_model):.10f}")


def timed_forward(model: nn.Module, inputs: torch.Tensor, use_autocast: bool) -> float:
    repeats = 30
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(repeats):
            with torch.autocast(
                device_type="cpu",
                dtype=torch.bfloat16,
                enabled=use_autocast,
            ):
                model(inputs)
    return (time.perf_counter() - start) / repeats


def mixed_precision_experiment() -> None:
    torch.manual_seed(71)
    model = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 32))
    model.eval()
    inputs = torch.randn(256, 64)

    with torch.no_grad():
        fp32_output = model(inputs)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            bf16_output = model(inputs)

    timed_forward(model, inputs, use_autocast=False)
    timed_forward(model, inputs, use_autocast=True)
    fp32_time = timed_forward(model, inputs, use_autocast=False)
    bf16_time = timed_forward(model, inputs, use_autocast=True)

    print("\nC. CPU mixed precision")
    print(
        {
            "mode": "fp32",
            "output_dtype": str(fp32_output.dtype),
            "finite": bool(torch.isfinite(fp32_output).all()),
            "seconds_per_forward": fp32_time,
        }
    )
    print(
        {
            "mode": "autocast_bf16",
            "output_dtype": str(bf16_output.dtype),
            "finite": bool(torch.isfinite(bf16_output).all()),
            "seconds_per_forward": bf16_time,
        }
    )
    difference = (fp32_output - bf16_output.float()).abs().max().item()
    print(f"max absolute output difference: {difference:.8f}")


def train_tiny_config(name: str, config: GPTConfig) -> dict[str, float | int | str]:
    torch.manual_seed(73)
    model = TinyGPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    batch_size = 4
    seq_len = 16
    steps = 12
    inputs = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    losses = []
    start = time.perf_counter()
    for _ in range(steps):
        _, loss = model(inputs, targets)
        assert loss is not None
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    elapsed = time.perf_counter() - start

    return {
        "config": name,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "tokens_per_second": batch_size * seq_len * steps / elapsed,
        "start_loss": losses[0],
        "end_loss": losses[-1],
    }


def scaling_experiment() -> None:
    configs = [
        ("small", GPTConfig(vocab_size=64, d_model=16, num_heads=2, num_layers=1)),
        ("medium", GPTConfig(vocab_size=64, d_model=32, num_heads=4, num_layers=2)),
        ("large", GPTConfig(vocab_size=64, d_model=48, num_heads=4, num_layers=3)),
    ]

    print("\nD. tiny scaling table")
    for name, config in configs:
        print(train_tiny_config(name, config))


def main() -> None:
    print("device: cpu")
    print("pytorch:", torch.__version__)
    clipping_experiment()
    accumulation_experiment()
    mixed_precision_experiment()
    scaling_experiment()


if __name__ == "__main__":
    main()
