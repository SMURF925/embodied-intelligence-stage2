"""Day 14: expose and reduce model exploitation in a toy planner."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def real_step(state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """The real environment clips each action to the safe range [-1, 1]."""
    return state + action.clamp(-1.0, 1.0)


def real_reward(state: torch.Tensor, action: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    next_state = real_step(state, action)
    return -(next_state - goal).square()


def model_reward(state: torch.Tensor, action: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """A biased model that becomes over-optimistic outside the data range."""
    # TODO: start from real_reward and add 1.5 * relu(abs(action) - 1) ** 2.
    return real_reward(state=state,action=action,goal=goal)+ 1.5*model_uncertainty(action=action)


def model_uncertainty(action: torch.Tensor) -> torch.Tensor:
    """Zero in the data range and growing uncertainty outside it."""
    # TODO: return relu(abs(action) - 1) ** 2.
    return torch.relu(abs(action)-1)**2


@dataclass(frozen=True)
class PlanResult:
    action: float
    model_score: float
    real_score: float
    uncertainty: float


def select_action(
    state: float,
    goal: float,
    candidates: torch.Tensor,
    uncertainty_beta: float = 0.0,
    action_limit: float | None = None,
) -> PlanResult:
    """Choose the candidate with the largest conservative model score."""
    # TODO:
    # 1. optionally remove candidates outside action_limit;
    if action_limit is not None:
        mask = candidates.abs() <= action_limit
        candidates = candidates[mask]

    # 2. compute model score - beta * uncertainty;
    model_scores = model_reward(state=state,action=candidates,goal=goal)
    uncertainties = model_uncertainty (candidates)
    conservative_scores = model_scores - uncertainty_beta*uncertainties


    # 3. choose argmax and report model/real scores and uncertainty.
    best = int(conservative_scores.argmax())
    selected_action = candidates[best]

    return PlanResult(
        action=float(selected_action),
        model_score=float(model_scores[best]),
        real_score=float(real_reward(state, selected_action, goal)),
        uncertainty=float(uncertainties[best]),
    )



def closed_loop_rollout(
    start: float,
    goal: float,
    candidates: torch.Tensor,
    horizon: int = 4,
    uncertainty_beta: float = 0.0,
    action_limit: float | None = None,
) -> list[dict[str, float]]:
    """Replan after every real environment step."""
    # TODO: repeatedly call select_action, execute real_step, and record each transition.
    trace = []
    state = start
    for _ in range(horizon):
        plan = select_action(state=state,goal=goal,candidates=candidates,uncertainty_beta=uncertainty_beta,action_limit=action_limit)

        next_state = float(
            real_step(
                torch.tensor(state),
                torch.tensor(plan.action),
            )
        )
        trace.append({
            "state": state,
            "action": plan.action,
            "next_state": next_state,
            "model_score":plan.model_score,
            "real_score":plan.real_score,
            "uncertainty":plan.uncertainty,
        })
        state = next_state
    return trace
def main() -> None:
    candidates = torch.linspace(-3.0, 3.0, 61)
    risky = select_action(0.0, 2.0, candidates)
    bounded = select_action(0.0, 2.0, candidates, action_limit=1.0)
    conservative = select_action(0.0, 2.0, candidates, uncertainty_beta=2.0)

    print("unprotected plan:", risky)
    print("bounded plan:", bounded)
    print("uncertainty-aware plan:", conservative)

    for name, kwargs in (
        ("unprotected", {}),
        ("bounded", {"action_limit": 1.0}),
        ("uncertainty-aware", {"uncertainty_beta": 2.0}),
    ):
        trace = closed_loop_rollout(0.0, 2.0, candidates, **kwargs)
        print(name, "final state:", trace[-1]["next_state"])


if __name__ == "__main__":
    main()
