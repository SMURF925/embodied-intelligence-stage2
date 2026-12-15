import torch

from stage2_5.labs.day07_video_patch import (
    TinyVideoAutoencoder,
    make_moving_square_video,
    patchify_3d,
    unpatchify_3d,
)


def test_moving_square_shape_and_constant_area() -> None:
    video = make_moving_square_video(batch_size=2, frames=6, square_size=3)
    assert video.shape == (2, 1, 6, 32, 32)
    assert torch.equal(video.sum(dim=(-1, -2)), torch.full((2, 1, 6), 9.0))


def test_patchify_shape_matches_hand_count() -> None:
    video = torch.randn(1, 3, 8, 32, 32)
    tokens = patchify_3d(video, (2, 8, 8))
    assert tokens.shape == (1, 64, 384)


def test_patchify_round_trip_is_exact() -> None:
    torch.manual_seed(0)
    video = torch.randn(2, 3, 4, 8, 8)
    tokens = patchify_3d(video, (2, 4, 4))
    recovered = unpatchify_3d(tokens, tuple(video.shape), (2, 4, 4))
    assert torch.equal(recovered, video)


def test_autoencoder_shapes_and_gradients() -> None:
    model = TinyVideoAutoencoder(channels=1, latent_channels=4)
    video = torch.rand(2, 1, 8, 16, 16)
    reconstruction, latent = model(video)
    assert reconstruction.shape == video.shape
    assert latent.shape == (2, 4, 4, 8, 8)
    (reconstruction - video).square().mean().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
