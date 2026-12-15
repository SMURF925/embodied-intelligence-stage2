import copy

import torch
from torch import nn

from stage2_5.labs.day06_training_engineering import (
    accumulated_mse_step,
    build_adamw_param_groups,
    global_grad_norm,
)


def test_adamw_groups_cover_each_trainable_parameter_once() -> None:
    model = nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8), nn.Linear(8, 2))
    groups = build_adamw_param_groups(model, weight_decay=0.1)
    grouped = [parameter for group in groups for parameter in group["params"]]
    expected = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert len(grouped) == len(expected)
    assert {id(parameter) for parameter in grouped} == {id(parameter) for parameter in expected}
    assert len({id(parameter) for parameter in grouped}) == len(grouped)


def test_bias_and_norm_parameters_have_no_weight_decay() -> None:
    model = nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8), nn.Linear(8, 2))
    groups = build_adamw_param_groups(model, weight_decay=0.1)
    no_decay_ids = {
        id(parameter)
        for group in groups
        if group["weight_decay"] == 0.0
        for parameter in group["params"]
    }
    for name, parameter in model.named_parameters():
        if name.endswith("bias") or parameter.ndim < 2:
            assert id(parameter) in no_decay_ids


def test_global_grad_norm_matches_manual_concatenation() -> None:
    model = nn.Linear(3, 2)
    model(torch.ones(4, 3)).sum().backward()
    expected = torch.cat([p.grad.flatten() for p in model.parameters()]).norm()
    assert torch.allclose(global_grad_norm(model.parameters()), expected)


def test_accumulation_matches_equal_sized_full_batch() -> None:
    torch.manual_seed(0)
    full_model = nn.Linear(3, 2)
    accumulated_model = copy.deepcopy(full_model)
    x = torch.randn(8, 3)
    y = torch.randn(8, 2)

    full_optimizer = torch.optim.SGD(full_model.parameters(), lr=0.1)
    full_optimizer.zero_grad()
    nn.functional.mse_loss(full_model(x), y).backward()
    full_optimizer.step()

    accumulated_optimizer = torch.optim.SGD(accumulated_model.parameters(), lr=0.1)
    accumulated_mse_step(
        accumulated_model,
        accumulated_optimizer,
        [(x[:4], y[:4]), (x[4:], y[4:])],
    )

    for full_parameter, accumulated_parameter in zip(
        full_model.parameters(), accumulated_model.parameters()
    ):
        assert torch.allclose(full_parameter, accumulated_parameter, atol=1e-6)


def test_clipping_limits_post_clip_norm() -> None:
    torch.manual_seed(1)
    model = nn.Linear(3, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.randn(4, 3) * 1000
    y = torch.randn(4, 2) * 1000
    metrics = accumulated_mse_step(model, optimizer, [(x, y)], max_grad_norm=0.5)
    assert metrics["grad_norm_before_clip"] > 0.5
    assert metrics["grad_norm_after_clip"] <= 0.50001
