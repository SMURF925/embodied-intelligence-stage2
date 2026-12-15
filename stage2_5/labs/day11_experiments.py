"""Day 11 experiments: latent pretraining versus direct action training."""

import copy
import json
from pathlib import Path

import torch
from torch import Tensor

from stage2_5.labs.day11_lapa import (
    LAPAToyModel,
    classification_step,
    copy_pretrained_backbone,
    make_synthetic_lapa_batch,
)


ARTIFACT_DIR = Path(__file__).parents[1] / "artifacts" / "day11"
SEEDS = [11, 23, 37, 53, 71]
ACTION_SAMPLE_SIZES = [16, 32, 64]
PRETRAIN_SAMPLES = 1200
PRETRAIN_STEPS = 80
ACTION_STEPS = 20
SHORT_ACTION_STEPS = 1


def accuracy_and_confusion(
    model: LAPAToyModel,
    obs: Tensor,
    language: Tensor,
    action: Tensor,
) -> tuple[float, Tensor, dict[str, object] | None]:
    """Return accuracy, true/predicted confusion, and one failure sample."""
    model.eval()
    with torch.no_grad():
        prediction = model.action_logits(obs, language).argmax(dim=-1)
    accuracy = (prediction == action).float().mean().item()
    flat = action * 4 + prediction
    matrix = torch.bincount(flat, minlength=16).reshape(4, 4)

    wrong = torch.nonzero(prediction != action).flatten()
    failure = None
    if len(wrong) > 0:
        index = wrong[0].item()
        failure = {
            "obs": obs[index].tolist(),
            "language_id": language[index].argmax().item(),
            "target_action": action[index].item(),
            "predicted_action": prediction[index].item(),
        }
    return accuracy, matrix, failure


def train_latent_model(seed: int) -> tuple[LAPAToyModel, float]:
    """Run stage-2 latent pseudo-label pretraining."""
    generator = torch.Generator().manual_seed(seed)
    obs, language, _, latent, _ = make_synthetic_lapa_batch(PRETRAIN_SAMPLES, generator)
    torch.manual_seed(seed)
    model = LAPAToyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(PRETRAIN_STEPS):
        classification_step(model, optimizer, obs, language, latent, "latent")

    model.eval()
    with torch.no_grad():
        accuracy = (model.latent_logits(obs, language).argmax(dim=-1) == latent).float().mean().item()
    return model, accuracy


def train_action_model(
    model: LAPAToyModel,
    obs: Tensor,
    language: Tensor,
    action: Tensor,
    steps: int = ACTION_STEPS,
) -> None:
    """Run the same stage-3 optimization for either initialization."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(steps):
        classification_step(model, optimizer, obs, language, action, "action")


def summarize(values: list[float]) -> dict[str, float]:
    tensor = torch.tensor(values)
    return {
        "mean": tensor.mean().item(),
        "std": tensor.std(unbiased=True).item(),
    }


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "directions": torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]]),
            "latent_lookup": torch.tensor([2, 0, 3, 1]),
        },
        ARTIFACT_DIR / "stage1_latent_codes.pt",
    )

    runs: list[dict[str, object]] = []
    short_budget_runs: list[dict[str, object]] = []
    latent_accuracies = []
    aggregate_confusions = {
        size: {
            "direct": torch.zeros(4, 4, dtype=torch.long),
            "pretrained": torch.zeros(4, 4, dtype=torch.long),
        }
        for size in ACTION_SAMPLE_SIZES
    }
    failures: dict[str, object] = {}

    for seed_index, seed in enumerate(SEEDS):
        latent_model, latent_accuracy = train_latent_model(seed)
        latent_accuracies.append(latent_accuracy)
        if seed_index == 0:
            torch.save(latent_model.state_dict(), ARTIFACT_DIR / "stage2_pretrained.pt")

        eval_obs, eval_language, _, _, eval_action = make_synthetic_lapa_batch(
            2000,
            torch.Generator().manual_seed(seed + 10_000),
        )

        for sample_size in ACTION_SAMPLE_SIZES:
            train_obs, train_language, _, _, train_action = make_synthetic_lapa_batch(
                sample_size,
                torch.Generator().manual_seed(seed * 100 + sample_size),
            )

            torch.manual_seed(seed * 1000 + sample_size)
            initial_model = LAPAToyModel()
            direct = copy.deepcopy(initial_model)
            pretrained = copy.deepcopy(initial_model)
            copy_pretrained_backbone(latent_model, pretrained)

            if sample_size == 16:
                short_direct = copy.deepcopy(initial_model)
                short_pretrained = copy.deepcopy(initial_model)
                copy_pretrained_backbone(latent_model, short_pretrained)
                train_action_model(
                    short_direct,
                    train_obs,
                    train_language,
                    train_action,
                    steps=SHORT_ACTION_STEPS,
                )
                train_action_model(
                    short_pretrained,
                    train_obs,
                    train_language,
                    train_action,
                    steps=SHORT_ACTION_STEPS,
                )
                short_direct_accuracy, _, short_direct_failure = accuracy_and_confusion(
                    short_direct, eval_obs, eval_language, eval_action
                )
                short_pretrained_accuracy, _, short_pretrained_failure = accuracy_and_confusion(
                    short_pretrained, eval_obs, eval_language, eval_action
                )
                short_budget_runs.append(
                    {
                        "seed": seed,
                        "action_samples": sample_size,
                        "action_steps": SHORT_ACTION_STEPS,
                        "direct_accuracy": short_direct_accuracy,
                        "pretrained_accuracy": short_pretrained_accuracy,
                        "direct_failure": short_direct_failure,
                        "pretrained_failure": short_pretrained_failure,
                    }
                )

            train_action_model(direct, train_obs, train_language, train_action)
            train_action_model(pretrained, train_obs, train_language, train_action)

            direct_accuracy, direct_matrix, direct_failure = accuracy_and_confusion(
                direct, eval_obs, eval_language, eval_action
            )
            pretrained_accuracy, pretrained_matrix, pretrained_failure = accuracy_and_confusion(
                pretrained, eval_obs, eval_language, eval_action
            )
            aggregate_confusions[sample_size]["direct"] += direct_matrix
            aggregate_confusions[sample_size]["pretrained"] += pretrained_matrix

            key = f"samples_{sample_size}_seed_{seed}"
            failures[key] = {
                "direct": direct_failure,
                "pretrained": pretrained_failure,
            }
            runs.append(
                {
                    "seed": seed,
                    "action_samples": sample_size,
                    "direct_accuracy": direct_accuracy,
                    "pretrained_accuracy": pretrained_accuracy,
                }
            )

            if seed_index == 0:
                torch.save(
                    direct.state_dict(),
                    ARTIFACT_DIR / f"stage3_direct_{sample_size}.pt",
                )
                torch.save(
                    pretrained.state_dict(),
                    ARTIFACT_DIR / f"stage3_pretrained_{sample_size}.pt",
                )

    summary = {}
    for sample_size in ACTION_SAMPLE_SIZES:
        matching = [run for run in runs if run["action_samples"] == sample_size]
        summary[str(sample_size)] = {
            "direct": summarize([float(run["direct_accuracy"]) for run in matching]),
            "pretrained": summarize([float(run["pretrained_accuracy"]) for run in matching]),
        }

    metrics = {
        "seeds": SEEDS,
        "pretrain_samples": PRETRAIN_SAMPLES,
        "pretrain_steps": PRETRAIN_STEPS,
        "action_steps": ACTION_STEPS,
        "short_budget": {
            "action_samples": 16,
            "action_steps": SHORT_ACTION_STEPS,
            "runs": short_budget_runs,
            "direct": summarize(
                [float(run["direct_accuracy"]) for run in short_budget_runs]
            ),
            "pretrained": summarize(
                [float(run["pretrained_accuracy"]) for run in short_budget_runs]
            ),
        },
        "latent_pretrain_accuracy": summarize(latent_accuracies),
        "runs": runs,
        "summary": summary,
        "aggregate_confusions": {
            str(size): {
                name: matrix.tolist()
                for name, matrix in methods.items()
            }
            for size, methods in aggregate_confusions.items()
        },
        "failures": failures,
    }
    metrics_path = ARTIFACT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("latent pretraining:", metrics["latent_pretrain_accuracy"])
    for sample_size, row in summary.items():
        print(f"action samples={sample_size}:", row)
    print(
        "short action budget:",
        {
            "action_samples": metrics["short_budget"]["action_samples"],
            "action_steps": metrics["short_budget"]["action_steps"],
            "direct": metrics["short_budget"]["direct"],
            "pretrained": metrics["short_budget"]["pretrained"],
        },
    )
    print("metrics:", metrics_path)


if __name__ == "__main__":
    main()
