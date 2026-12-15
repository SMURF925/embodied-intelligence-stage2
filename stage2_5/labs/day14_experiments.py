"""Day 14 closed-loop traces and uncertainty-penalty sweep."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from stage2_5.labs.day14_closed_loop_planning import (
    closed_loop_rollout,
    select_action,
)


def main() -> None:
    candidates = torch.linspace(-3.0, 3.0, 61)
    methods = {
        "unprotected": {},
        "bounded": {"action_limit": 1.0},
        "uncertainty-aware": {"uncertainty_beta": 2.0},
    }

    single_step = {
        name: vars(select_action(0.0, 2.0, candidates, **kwargs))
        for name, kwargs in methods.items()
    }
    traces = {
        name: closed_loop_rollout(
            0.0,
            2.0,
            candidates,
            horizon=4,
            **kwargs,
        )
        for name, kwargs in methods.items()
    }

    beta_sweep = {}
    for beta in (0.0, 0.5, 1.0, 2.0, 4.0):
        trace = closed_loop_rollout(
            0.0,
            2.0,
            candidates,
            horizon=4,
            uncertainty_beta=beta,
        )
        beta_sweep[str(beta)] = {
            "first_action": trace[0]["action"],
            "states_after_steps": [step["next_state"] for step in trace],
            "final_state": trace[-1]["next_state"],
        }

    payload = {
        "single_step": single_step,
        "traces": traces,
        "beta_sweep": beta_sweep,
    }
    artifact_dir = Path(__file__).parents[1] / "artifacts" / "day14"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    output_path = artifact_dir / "metrics.json"
    output_path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )

    for name, trace in traces.items():
        print(name, "actions:", [step["action"] for step in trace])
        print(name, "states:", [step["next_state"] for step in trace])
    print("beta sweep:")
    for beta, result in beta_sweep.items():
        print(beta, result)
    print("metrics:", output_path)


if __name__ == "__main__":
    main()
