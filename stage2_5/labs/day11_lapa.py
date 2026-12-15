"""Day 11 lab: a small three-stage latent-action pretraining experiment."""

import copy

import torch
from torch import Tensor, nn


def make_synthetic_lapa_batch(
    num_samples: int,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return obs, language one-hot, next_obs, latent labels, real actions."""
    # TODO(Day 11): create positions and four language-conditioned moves.
    directions = torch.tensor([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]])
    action = torch.randint(0, 4, (num_samples,),generator=generator)
    obs = torch.rand((num_samples,2),generator=generator)
    language = nn.functional.one_hot(action, num_classes=4).float()
    movement = directions[action]
    next_obs = obs + movement
    latent_lookup = torch.tensor([2, 0, 3, 1])
    latent = latent_lookup[action]
    return obs,language,next_obs,latent,action

class LAPAToyModel(nn.Module):
    def __init__(
        self,
        obs_dim: int = 2,
        language_dim: int = 4,
        hidden_dim: int = 32,
        num_latents: int = 4,
        num_actions: int = 4,
    ) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim + language_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.latent_head = nn.Linear(hidden_dim, num_latents)
        self.action_head = nn.Linear(hidden_dim, num_actions)

    def features(self, obs: Tensor, language: Tensor) -> Tensor:
        return self.backbone(torch.cat((obs, language), dim=-1))

    def latent_logits(self, obs: Tensor, language: Tensor) -> Tensor:
        # TODO(Day 11): predict stage-2 latent pseudo-labels.
        conbined = torch.cat([obs,language],dim=1)
        features = self.backbone(conbined)
        logits = self.latent_head(features)
        return logits


    def action_logits(self, obs: Tensor, language: Tensor) -> Tensor:
        # TODO(Day 11): predict stage-3 real actions.
        conbined = torch.cat([obs,language],dim=1)
        features = self.backbone(conbined)
        logits = self.action_head(features)
        return logits


def classification_step(
    model: LAPAToyModel,
    optimizer: torch.optim.Optimizer,
    obs: Tensor,
    language: Tensor,
    labels: Tensor,
    head: str,
) -> float:
    """Train either the latent head or action head for one step."""
    # TODO(Day 11): select the requested head, compute CE, backward, and step.
    if head =="latent":
        optimizer.zero_grad()
        #logits = model.latent_head(obs,language)
        logits = model.latent_logits(obs, language)
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        value = loss.item()
        return value
    elif head == "action":
        optimizer.zero_grad()
        #logits = model.action_head(obs,language)
        logits = model.action_logits(obs, language)
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        value = loss.item()
        return value
    else:
        raise ValueError(f"unknown head: {head}")



def copy_pretrained_backbone(source: LAPAToyModel, target: LAPAToyModel) -> None:
    """Copy only the representation learned during latent pretraining."""
    # TODO(Day 11): copy backbone parameters without sharing storage.

    target.backbone.load_state_dict(
        source.backbone.state_dict()
        )


def demo() -> None:
    generator = torch.Generator().manual_seed(37)
    obs, language, _, latent, action = make_synthetic_lapa_batch(256, generator)
    pretrained = LAPAToyModel()
    optimizer = torch.optim.Adam(pretrained.parameters(), lr=1e-2)
    for _ in range(50):
        classification_step(pretrained, optimizer, obs, language, latent, "latent")

    finetuned = LAPAToyModel()
    copy_pretrained_backbone(pretrained, finetuned)
    direct = copy.deepcopy(LAPAToyModel())
    print("latent accuracy:", (pretrained.latent_logits(obs, language).argmax(-1) == latent).float().mean())
    print("prepared models:", type(finetuned).__name__, type(direct).__name__, action.shape)


if __name__ == "__main__":
    demo()
