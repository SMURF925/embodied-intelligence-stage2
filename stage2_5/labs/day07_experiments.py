"""Day 7 experiments: patch counts and tiny video autoencoder artifacts."""

import json
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor, nn

from stage2_5.labs.day07_video_patch import (
    TinyVideoAutoencoder,
    make_moving_square_video,
    patchify_3d,
    unpatchify_3d,
)


ARTIFACT_DIR = Path(__file__).parents[1] / "artifacts" / "day07"


def save_grayscale_gif(video: Tensor, path: Path, scale: float = 1.0) -> None:
    """Save a [1,1,T,H,W] tensor in [0,1] as an animated GIF."""
    frames = video.detach().cpu()[0, 0]
    images = []
    for frame in frames:
        pixels = (frame * scale).clamp(0, 1).mul(255).to(torch.uint8).numpy()
        images.append(Image.fromarray(pixels, mode="L"))
    images[0].save(path, save_all=True, append_images=images[1:], duration=220, loop=0)


def patch_table(video: Tensor) -> list[dict[str, object]]:
    rows = []
    for patch_size in [(1, 4, 4), (2, 8, 8), (4, 8, 8)]:
        tokens = patchify_3d(video, patch_size)
        recovered = unpatchify_3d(tokens, tuple(video.shape), patch_size)
        rows.append(
            {
                "patch": patch_size,
                "token_count": tokens.shape[1],
                "token_dim": tokens.shape[2],
                "round_trip_max_error": (recovered - video).abs().max().item(),
            }
        )
    return rows


def train_autoencoder(video: Tensor) -> tuple[TinyVideoAutoencoder, list[float]]:
    torch.manual_seed(79)
    model = TinyVideoAutoencoder(channels=1, latent_channels=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []

    for step in range(301):
        reconstruction, _ = model(video)
        loss = nn.functional.mse_loss(reconstruction, video)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step % 50 == 0:
            print(f"step={step:03d} mse={loss.item():.8f}")

    return model, losses


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    video = make_moving_square_video()

    print("video shape:", tuple(video.shape))
    rows = patch_table(video)
    print("\npatch table")
    for row in rows:
        print(row)

    print("\nautoencoder training")
    model, losses = train_autoencoder(video)
    model.eval()
    with torch.no_grad():
        reconstruction, latent = model(video)
    difference = (video - reconstruction).abs()

    input_elements = video.numel()
    latent_elements = latent.numel()
    metrics = {
        "video_shape": list(video.shape),
        "latent_shape": list(latent.shape),
        "reconstruction_shape": list(reconstruction.shape),
        "start_mse": losses[0],
        "end_mse": nn.functional.mse_loss(reconstruction, video).item(),
        "latent_over_input": latent_elements / input_elements,
        "compression_factor": input_elements / latent_elements,
        "patch_table": rows,
    }

    original_path = ARTIFACT_DIR / "original.gif"
    reconstruction_path = ARTIFACT_DIR / "reconstruction.gif"
    difference_path = ARTIFACT_DIR / "difference_x4.gif"
    metrics_path = ARTIFACT_DIR / "metrics.json"
    save_grayscale_gif(video, original_path)
    save_grayscale_gif(reconstruction, reconstruction_path)
    save_grayscale_gif(difference, difference_path, scale=4.0)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nmetrics")
    print(json.dumps(metrics, indent=2))
    print("\nartifacts")
    for path in [original_path, reconstruction_path, difference_path, metrics_path]:
        print(path)


if __name__ == "__main__":
    main()
