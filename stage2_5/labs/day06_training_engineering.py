"""Day 6 lab: optimizer grouping, gradient norms, clipping, and accumulation."""

from collections.abc import Iterable

import torch
from torch import Tensor, nn


def build_adamw_param_groups(
    model: nn.Module,
    weight_decay: float,
) -> list[dict[str, object]]:
    """Apply decay to matrix-like parameters, not biases or norm scales."""
    # TODO(Day 6): partition trainable parameters once, with no overlap.
    decay_params = []
    no_decay_params = []

    for _,parameter in model.named_parameters():
        if not parameter.requires_grad :
            continue

        if parameter.ndim >= 2:
            decay_params.append(parameter)
        else:
            no_decay_params.append(parameter)
    return [
    {"params": decay_params, "weight_decay": weight_decay},
    {"params": no_decay_params, "weight_decay": 0.0},
    ]





def global_grad_norm(parameters: Iterable[nn.Parameter]) -> Tensor:
    """Return the L2 norm over all existing parameter gradients."""
    # TODO(Day 6): combine per-parameter gradient L2 norms.
    norms = []
    for parameter in parameters:
        if parameter.grad is None:
            continue

        norm = torch.linalg.vector_norm(parameter.grad)
        norms.append(norm)

    if not norms:
        return torch.tensor(0.0)

    return torch.linalg.vector_norm(torch.stack(norms))

def accumulated_mse_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    microbatches: list[tuple[Tensor, Tensor]],
    max_grad_norm: float | None = None,
) -> dict[str, float]:
    """Run one optimizer step using equally sized MSE microbatches."""
    # TODO(Day 6): zero, accumulate normalized losses, optionally clip, then step.
    optimizer.zero_grad()
    total_loss = 0

    for microbatch in microbatches:
        prediction = model(microbatch[0])
        loss = nn.functional.mse_loss(prediction, microbatch[1])
        total_loss+= loss.item()
        normalized_loss = loss / len(microbatches)
        normalized_loss.backward()


    grad_norm_before_clip = global_grad_norm(model.parameters())
    grad_norm_after_clip = grad_norm_before_clip

    if max_grad_norm is not None:
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        grad_norm_after_clip = global_grad_norm(model.parameters())

    optimizer.step()

    return {
        "loss": total_loss / len(microbatches),
        "grad_norm_before_clip": grad_norm_before_clip.item(),
        "grad_norm_after_clip": grad_norm_after_clip.item(),
    }


def demo() -> None:
    torch.manual_seed(29)
    model = nn.Sequential(
        nn.Linear(4, 16),
        nn.LayerNorm(16),
        nn.GELU(),
        nn.Linear(16, 2),
    )
    groups = build_adamw_param_groups(model, weight_decay=0.1)
    optimizer = torch.optim.AdamW(groups, lr=1e-2)
    microbatches = [(torch.randn(4, 4), torch.randn(4, 2)) for _ in range(2)]
    metrics = accumulated_mse_step(model, optimizer, microbatches, max_grad_norm=1.0)
    print(metrics)


if __name__ == "__main__":
    demo()
