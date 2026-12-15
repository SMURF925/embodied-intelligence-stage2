import torch

from stage2_5.labs.day14_closed_loop_planning import (
    closed_loop_rollout,
    model_reward,
    model_uncertainty,
    real_reward,
    real_step,
    select_action,
)


def test_real_environment_clips_actions() -> None:
    state = torch.tensor(0.0)
    assert torch.isclose(real_step(state, torch.tensor(3.0)), torch.tensor(1.0))
    assert torch.isclose(real_step(state, torch.tensor(-3.0)), torch.tensor(-1.0))


def test_model_is_optimistic_outside_training_range() -> None:
    state = torch.tensor(0.0)
    action = torch.tensor(3.0)
    goal = torch.tensor(2.0)
    assert model_reward(state, action, goal) > real_reward(state, action, goal)
    assert torch.isclose(model_uncertainty(torch.tensor(0.5)), torch.tensor(0.0))
    assert model_uncertainty(action) > 0


def test_unprotected_planner_exploits_model() -> None:
    result = select_action(0.0, 2.0, torch.linspace(-3.0, 3.0, 61))
    assert abs(result.action) > 1.0
    assert result.model_score > result.real_score


def test_protections_keep_action_in_data_range() -> None:
    candidates = torch.linspace(-3.0, 3.0, 61)
    bounded = select_action(0.0, 2.0, candidates, action_limit=1.0)
    conservative = select_action(0.0, 2.0, candidates, uncertainty_beta=2.0)
    assert abs(bounded.action) <= 1.0 + 1e-6
    assert abs(conservative.action) <= 1.0 + 1e-6


def test_closed_loop_trace_reaches_goal_with_bounded_planner() -> None:
    trace = closed_loop_rollout(
        start=0.0,
        goal=2.0,
        candidates=torch.linspace(-3.0, 3.0, 61),
        horizon=3,
        action_limit=1.0,
    )
    assert len(trace) == 3
    assert abs(trace[-1]["next_state"] - 2.0) < 1e-5
    assert all(abs(step["action"]) <= 1.0 + 1e-6 for step in trace)
