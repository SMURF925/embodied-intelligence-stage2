"""Day 13: a tiny joint world-action model and its controls."""

from __future__ import annotations

import torch
from torch import nn


def make_synthetic_batch(
    batch_size: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create condition=[state, goal], action, and next_state tensors."""
    # TODO: sample state and goal in [-1, 1].
    # Use action = 0.5 * (goal - state), then next_state = state + action.
    state = torch.rand((batch_size,1),generator=generator)
    state = state*2-1
    goal  = torch. rand((batch_size,1),generator=generator)
    goal = goal*2 -1
    condition = torch.cat([state,goal],dim=1)
    action = 0.5 * (goal - state)
    next_state = state + action
    return condition,action , next_state



def shuffle_actions(
    actions: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return actions in a non-identity random order and the permutation."""
    # TODO: sample a permutation; if it is identity, rotate it by one position.
    permutation = torch.randperm(actions.shape[0],generator=generator)
    identity = torch.arange(actions.shape[0])
    if torch.equal(identity,permutation):
        permutation = torch.roll(permutation,1)

    shuffled = actions[permutation]
    return shuffled,permutation




class JointWAM(nn.Module):
    """Shared representation with an action head and a future-state head."""

    def __init__(self, condition_dim: int = 2, hidden_dim: int = 32) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.action_head = nn.Linear(hidden_dim, 1)
        self.future_head = nn.Linear(hidden_dim, 1)

    def forward(self, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # TODO: pass condition through the shared backbone and both heads.
        features = self.backbone(condition)
        predicted_action = self.action_head(features)
        predicted_future = self.future_head(features)

        return predicted_action,predicted_future


def joint_losses(
    predicted_action: torch.Tensor,
    predicted_future: torch.Tensor,
    target_action: torch.Tensor,
    target_future: torch.Tensor,
    lambda_future: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Calculate action, future, and weighted total MSE losses."""
    # TODO: return a dict with keys action, future, and total.
    action_loss = (predicted_action - target_action).square().mean()
    future_loss = (predicted_future - target_future).square().mean()
    total_losses = action_loss + lambda_future * future_loss
    return {
    "action": action_loss,
    "future": future_loss,
    "total": total_losses,
    }

def train_steps(
    model: JointWAM,
    condition: torch.Tensor,
    action: torch.Tensor,
    next_state: torch.Tensor,
    steps: int = 200,
    learning_rate: float = 3e-2,
    lambda_future: float = 1.0,
) -> dict[str, float]:
    """Run a small full-batch training loop and return final losses."""
    # TODO: optimize the total joint loss, then return detached float metrics.
    optimizer = torch.optim.Adam(model.parameters(),learning_rate)
    for _ in range(steps):
        optimizer.zero_grad()
        predicted_action,predicted_future = model(condition)
        losses = joint_losses(predicted_action,predicted_future,action,next_state,lambda_future =lambda_future)
        losses["total"].backward()

        optimizer.step()
    with torch.no_grad():
        predicted_action, predicted_future = model(condition)
        final_losses = joint_losses(
            predicted_action,
            predicted_future,
            action,
            next_state,
            lambda_future=lambda_future,
        )
    return {
        key: float(value.detach())
        for key, value in final_losses.items()
    }



def main() -> None:
    generator = torch.Generator().manual_seed(13)
    condition, action, next_state = make_synthetic_batch(128, generator)

    torch.manual_seed(13)
    model = JointWAM()
    before_action, before_future = model(condition)
    before = joint_losses(before_action, before_future, action, next_state)
    after = train_steps(model, condition, action, next_state)

    print("condition shape:", tuple(condition.shape))
    print("action shape:", tuple(action.shape))
    print("next state shape:", tuple(next_state.shape))
    print("loss before training:", {key: float(value) for key, value in before.items()})
    print("loss after training:", after)

    shuffled_action, permutation = shuffle_actions(action, generator)
    print("shuffle changed pairing:", not torch.equal(permutation, torch.arange(len(action))))
    original_values = torch.sort(action.flatten()).values
    shuffled_values = torch.sort(shuffled_action.flatten()).values
    print("action values preserved:", torch.equal(original_values, shuffled_values))
    print("shuffled shape:", tuple(shuffled_action.shape))


if __name__ == "__main__":
    main()
