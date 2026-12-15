import torch

from stage2_5.labs.day13_joint_wam import (
    JointWAM,
    joint_losses,
    make_synthetic_batch,
    shuffle_actions,
    train_steps,
)


def test_synthetic_dynamics_are_consistent() -> None:
    condition, action, next_state = make_synthetic_batch(
        20, torch.Generator().manual_seed(0)
    )
    state = condition[:, :1]
    goal = condition[:, 1:]
    assert condition.shape == (20, 2)
    assert action.shape == next_state.shape == (20, 1)
    assert torch.allclose(action, 0.5 * (goal - state))
    assert torch.allclose(next_state, state + action)


def test_joint_model_shapes() -> None:
    model = JointWAM(hidden_dim=16)
    predicted_action, predicted_future = model(torch.randn(7, 2))
    assert predicted_action.shape == (7, 1)
    assert predicted_future.shape == (7, 1)


def test_joint_loss_weighting() -> None:
    zeros = torch.zeros(4, 1)
    ones = torch.ones(4, 1)
    losses = joint_losses(zeros, zeros, ones, 2 * ones, lambda_future=0.25)
    assert torch.isclose(losses["action"], torch.tensor(1.0))
    assert torch.isclose(losses["future"], torch.tensor(4.0))
    assert torch.isclose(losses["total"], torch.tensor(2.0))


def test_shuffle_preserves_values_but_changes_pairing() -> None:
    actions = torch.arange(8, dtype=torch.float32).unsqueeze(-1)
    shuffled, permutation = shuffle_actions(actions, torch.Generator().manual_seed(1))
    assert not torch.equal(permutation, torch.arange(8))
    assert torch.equal(torch.sort(shuffled.flatten()).values, actions.flatten())


def test_training_reduces_both_losses() -> None:
    generator = torch.Generator().manual_seed(2)
    condition, action, next_state = make_synthetic_batch(128, generator)
    torch.manual_seed(2)
    model = JointWAM()
    with torch.no_grad():
        predicted_action, predicted_future = model(condition)
        before = joint_losses(predicted_action, predicted_future, action, next_state)
    after = train_steps(model, condition, action, next_state, steps=250)
    assert after["action"] < float(before["action"]) * 0.2
    assert after["future"] < float(before["future"]) * 0.2
