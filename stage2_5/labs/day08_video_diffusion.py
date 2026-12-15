"""Day 8 lab: a tiny conditional video-noise predictor."""

import torch
from torch import Tensor, nn


def linear_beta_schedule(
    num_steps: int,
    beta_start: float = 1e-4,
    beta_end: float = 2e-2,
) -> tuple[Tensor, Tensor]:
    """Return betas and cumulative alpha products."""
    # TODO(Day 8): create betas, alphas=1-betas, and alpha_bars=cumprod(alphas).
    betas = torch.linspace(
        beta_start,
        beta_end,
        num_steps
    )
    alphas = 1 - betas
    alpha_bars = torch.cumprod(alphas,dim=0)


    return betas , alpha_bars


def q_sample(clean: Tensor, timestep: Tensor, noise: Tensor, alpha_bars: Tensor) -> Tensor:
    """Sample q(x_t | x_0) for a batch of timesteps."""
    # TODO(Day 8): gather per-example alpha_bar and broadcast over video axes.
    selected_clean = alpha_bars[timestep].reshape(-1,1,1,1,1)
    selected_noise = torch.sqrt(1 - selected_clean)
    selected_clean = selected_clean.sqrt()

    noisy = selected_clean*clean + selected_noise*noise

    return noisy





class ConditionalVideoDenoiser(nn.Module):
    def __init__(
        self,
        channels: int = 1,
        hidden_dim: int = 16,
        num_steps: int = 100,
        num_conditions: int = 4,
    ) -> None:
        super().__init__()
        self.time_embedding = nn.Embedding(num_steps, hidden_dim)
        self.condition_embedding = nn.Embedding(num_conditions, hidden_dim)
        self.network = nn.Sequential(
            nn.Conv3d(channels + 2 * hidden_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden_dim, channels, 3, padding=1),
        )

    def forward(self, noisy: Tensor, timestep: Tensor, condition: Tensor) -> Tensor:
        # TODO(Day 8): broadcast embeddings, concatenate, and predict noise.
        b , _,t,h,w = noisy.shape
        t_embedding = self.time_embedding(timestep).reshape(b,-1,1,1,1)
        t_embedding = t_embedding.expand(-1,-1,t,h,w)
        c_embedding = self.condition_embedding(condition).reshape(b,-1,1,1,1)
        c_embedding = c_embedding.expand(-1,-1,t,h,w)
        conbined = torch.cat([noisy,t_embedding,c_embedding],dim = 1)
        return self.network(conbined)



def shuffle_conditions(condition: Tensor, generator: torch.Generator | None = None) -> Tensor:
    """Return the same condition values in a random batch order."""
    # TODO(Day 8): permute only the batch dimension.
    order = torch.randperm(len(condition),generator=generator)
    shuffled = condition[order]

    return shuffled


def demo() -> None:
    torch.manual_seed(31)
    clean = torch.rand(4, 1, 4, 16, 16)
    noise = torch.randn_like(clean)
    timestep = torch.tensor([0, 10, 50, 99])
    condition = torch.tensor([0, 1, 2, 3])
    _, alpha_bars = linear_beta_schedule(100)
    noisy = q_sample(clean, timestep, noise, alpha_bars)
    model = ConditionalVideoDenoiser()
    prediction = model(noisy, timestep, condition)
    print("clean/noisy/prediction:", clean.shape, noisy.shape, prediction.shape)
    print("loss:", nn.functional.mse_loss(prediction, noise).item())
    print("shuffled conditions:", shuffle_conditions(condition))


if __name__ == "__main__":
    demo()
