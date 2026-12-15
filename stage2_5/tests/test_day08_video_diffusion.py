import torch

from stage2_5.labs.day08_video_diffusion import (
    ConditionalVideoDenoiser,
    linear_beta_schedule,
    q_sample,
    shuffle_conditions,
)


def test_schedule_shapes_and_monotonicity() -> None:
    betas, alpha_bars = linear_beta_schedule(20)
    assert betas.shape == alpha_bars.shape == (20,)
    assert torch.all(betas[1:] >= betas[:-1])
    assert torch.all(alpha_bars[1:] <= alpha_bars[:-1])
    assert torch.all((betas > 0) & (betas < 1))


def test_q_sample_known_endpoints() -> None:
    clean = torch.ones(2, 1, 2, 2, 2)
    noise = torch.full_like(clean, 3.0)
    alpha_bars = torch.tensor([1.0, 0.0])
    sampled = q_sample(clean, torch.tensor([0, 1]), noise, alpha_bars)
    assert torch.equal(sampled[0], clean[0])
    assert torch.equal(sampled[1], noise[1])


def test_denoiser_shape_and_gradients() -> None:
    model = ConditionalVideoDenoiser(channels=2, hidden_dim=8, num_steps=10)
    noisy = torch.randn(3, 2, 4, 8, 8)
    prediction = model(noisy, torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]))
    assert prediction.shape == noisy.shape
    prediction.square().mean().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_condition_changes_prediction() -> None:
    torch.manual_seed(0)
    model = ConditionalVideoDenoiser(channels=1, hidden_dim=8, num_steps=10)
    noisy = torch.randn(2, 1, 2, 4, 4)
    timestep = torch.tensor([3, 3])
    first = model(noisy, timestep, torch.tensor([0, 0]))
    second = model(noisy, timestep, torch.tensor([1, 1]))
    assert not torch.allclose(first, second)


def test_shuffle_preserves_condition_multiset() -> None:
    condition = torch.tensor([0, 1, 2, 3, 1, 2])
    generator = torch.Generator().manual_seed(4)
    shuffled = shuffle_conditions(condition, generator)
    assert torch.equal(condition.sort().values, shuffled.sort().values)
