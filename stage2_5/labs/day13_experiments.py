"""Controlled Day 13 comparisons on held-out synthetic data."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

from stage2_5.labs.day13_joint_wam import (
    JointWAM,
    joint_losses,
    make_synthetic_batch,
    shuffle_actions,
    train_steps,
)


CONFIGS = {
    "action-only": {"lambda_future": 0.0, "shuffle_actions": False},
    "joint": {"lambda_future": 1.0, "shuffle_actions": False},
    "joint-shuffled": {"lambda_future": 1.0, "shuffle_actions": True},
    "future-heavy": {"lambda_future": 100.0, "shuffle_actions": False},
}
SEEDS = [13, 23, 37, 53, 71]


def evaluate(
    model: JointWAM,
    condition: torch.Tensor,
    action: torch.Tensor,
    next_state: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        predicted_action, predicted_future = model(condition)
        losses = joint_losses(
            predicted_action,
            predicted_future,
            action,
            next_state,
        )
    return {
        "action_loss": float(losses["action"]),
        "future_loss": float(losses["future"]),
    }


def run_one(seed: int, config: dict[str, float | bool]) -> dict[str, float]:
    train_condition, train_action, train_next = make_synthetic_batch(
        64,
        torch.Generator().manual_seed(seed),
    )
    test_condition, test_action, test_next = make_synthetic_batch(
        512,
        torch.Generator().manual_seed(seed + 1_000),
    )

    if config["shuffle_actions"]:
        train_action, _ = shuffle_actions(
            train_action,
            torch.Generator().manual_seed(seed + 3_000),
        )

    # Reusing the same seed gives every configuration the same initialization.
    torch.manual_seed(seed + 2_000)
    model = JointWAM(hidden_dim=16)
    train_steps(
        model,
        train_condition,
        train_action,
        train_next,
        steps=50,
        learning_rate=1e-2,
        lambda_future=float(config["lambda_future"]),
    )
    return evaluate(model, test_condition, test_action, test_next)


def main() -> None:
    per_config: dict[str, list[dict[str, float]]] = {}
    summary: dict[str, dict[str, float | list[dict[str, float]]]] = {}

    for name, config in CONFIGS.items():
        runs = [run_one(seed, config) for seed in SEEDS]
        per_config[name] = runs
        action_values = [run["action_loss"] for run in runs]
        future_values = [run["future_loss"] for run in runs]
        summary[name] = {
            "lambda_future": float(config["lambda_future"]),
            "shuffle_actions": bool(config["shuffle_actions"]),
            "action_loss_mean": statistics.mean(action_values),
            "action_loss_std": statistics.pstdev(action_values),
            "future_loss_mean": statistics.mean(future_values),
            "future_loss_std": statistics.pstdev(future_values),
            "runs": runs,
        }

    artifact_dir = Path(__file__).parents[1] / "artifacts" / "day13"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    output_path = artifact_dir / "metrics.json"
    output_path.write_text(
        json.dumps(summary, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )

    print("held-out results across 5 seeds")
    for name, metrics in summary.items():
        print(
            name,
            {
                "action_loss": (
                    f"{metrics['action_loss_mean']:.6f} "
                    f"+/- {metrics['action_loss_std']:.6f}"
                ),
                "future_loss": (
                    f"{metrics['future_loss_mean']:.6f} "
                    f"+/- {metrics['future_loss_std']:.6f}"
                ),
            },
        )
    print("metrics:", output_path)


if __name__ == "__main__":
    main()
