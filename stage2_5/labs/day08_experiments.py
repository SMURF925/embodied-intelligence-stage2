"""Day 8 experiments: noise levels, conditional training, and condition shuffle."""

import json
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor, nn

from stage2_5.labs.day08_video_diffusion import (
    ConditionalVideoDenoiser,
    linear_beta_schedule,
    q_sample,
)


ARTIFACT_DIR = Path(__file__).parents[1] / "artifacts" / "day08"
NUM_STEPS = 100


def make_direction_templates() -> Tensor:
    """Return one deterministic [1,4,16,16] video for each direction ID."""
    videos = torch.zeros(4, 1, 4, 16, 16)
    square_size = 3
    for condition in range(4):
        for frame in range(4):
            if condition == 0:  # left
                top, left = 6, 11 - 2 * frame
            elif condition == 1:  # right
                top, left = 6, 2 + 2 * frame
            elif condition == 2:  # up
                top, left = 11 - 2 * frame, 6
            else:  # down
                top, left = 2 + 2 * frame, 6
            videos[condition, 0, frame, top : top + square_size, left : left + square_size] = 1
    return videos


def save_grayscale_gif(video: Tensor, path: Path) -> None:
    frames = video.detach().cpu()[0, 0]
    images = []
    for frame in frames:
        pixels = frame.clamp(0, 1).mul(255).to(torch.uint8).numpy()
        images.append(Image.fromarray(pixels, mode="L"))
    images[0].save(path, save_all=True, append_images=images[1:], duration=260, loop=0)


def save_loss_curve(losses: list[float], path: Path) -> None:
    width, height, margin = 720, 420, 45
    x_scale = (width - 2 * margin) / max(1, len(losses) - 1)
    low, high = min(losses), max(losses)
    y_scale = (height - 2 * margin) / max(high - low, 1e-12)
    points = " ".join(
        f"{margin + index * x_scale:.2f},{height - margin - (loss - low) * y_scale:.2f}"
        for index, loss in enumerate(losses)
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
<rect width="100%" height="100%" fill="white"/>
<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#333"/>
<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#333"/>
<polyline points="{points}" fill="none" stroke="#1565c0" stroke-width="2"/>
<text x="{width/2}" y="{height-8}" text-anchor="middle" font-family="sans-serif">training step</text>
<text x="12" y="22" font-family="sans-serif">MSE {high:.4f} to {low:.4f}</text>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def train_model(
    templates: Tensor,
    alpha_bars: Tensor,
) -> tuple[ConditionalVideoDenoiser, list[float]]:
    torch.manual_seed(83)
    model = ConditionalVideoDenoiser(channels=1, hidden_dim=8, num_steps=NUM_STEPS)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    losses = []
    batch_size = 16

    for step in range(501):
        condition = torch.randint(0, 4, (batch_size,))
        clean = templates[condition]
        timestep = torch.randint(0, NUM_STEPS, (batch_size,))
        noise = torch.randn_like(clean)
        noisy = q_sample(clean, timestep, noise, alpha_bars)
        prediction = model(noisy, timestep, condition)
        loss = nn.functional.mse_loss(prediction, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if step % 100 == 0:
            print(f"step={step:04d} noise_mse={loss.item():.6f}")

    return model, losses


def evaluate_condition_shuffle(
    model: ConditionalVideoDenoiser,
    templates: Tensor,
    alpha_bars: Tensor,
) -> tuple[float, float]:
    generator = torch.Generator().manual_seed(89)
    condition = torch.arange(4).repeat(16)
    shuffled = condition.roll(1)
    clean = templates[condition]
    timestep = torch.full((len(condition),), 90, dtype=torch.long)
    noise = torch.randn(clean.shape, generator=generator)
    noisy = q_sample(clean, timestep, noise, alpha_bars)

    with torch.no_grad():
        correct_prediction = model(noisy, timestep, condition)
        shuffled_prediction = model(noisy, timestep, shuffled)
    correct_mse = nn.functional.mse_loss(correct_prediction, noise).item()
    shuffled_mse = nn.functional.mse_loss(shuffled_prediction, noise).item()
    return correct_mse, shuffled_mse


def save_noise_levels(templates: Tensor, alpha_bars: Tensor) -> list[dict[str, float | int | str]]:
    generator = torch.Generator().manual_seed(97)
    clean = templates[1:2]
    fixed_noise = torch.randn(clean.shape, generator=generator)
    rows = []
    for timestep_value in [0, 50, 99]:
        timestep = torch.tensor([timestep_value])
        noisy = q_sample(clean, timestep, fixed_noise, alpha_bars)
        path = ARTIFACT_DIR / f"noisy_t{timestep_value:03d}.gif"
        save_grayscale_gif(noisy, path)
        rows.append(
            {
                "timestep": timestep_value,
                "alpha_bar": alpha_bars[timestep_value].item(),
                "artifact": str(path),
            }
        )
    return rows


def save_denoising_progress(
    model: ConditionalVideoDenoiser,
    templates: Tensor,
    alpha_bars: Tensor,
) -> list[str]:
    generator = torch.Generator().manual_seed(101)
    clean = templates[1:2]
    condition = torch.tensor([1])
    fixed_noise = torch.randn(clean.shape, generator=generator)
    current = q_sample(clean, torch.tensor([99]), fixed_noise, alpha_bars)
    saved_paths = []
    checkpoints = {99, 66, 33, 0}

    model.eval()
    with torch.no_grad():
        for step in reversed(range(NUM_STEPS)):
            timestep = torch.tensor([step])
            predicted_noise = model(current, timestep, condition)
            alpha_bar = alpha_bars[step]
            predicted_clean = (
                current - torch.sqrt(1 - alpha_bar) * predicted_noise
            ) / torch.sqrt(alpha_bar)
            predicted_clean = predicted_clean.clamp(0, 1)

            if step in checkpoints:
                path = ARTIFACT_DIR / f"denoise_t{step:03d}.gif"
                save_grayscale_gif(predicted_clean, path)
                saved_paths.append(str(path))

            if step > 0:
                previous_alpha_bar = alpha_bars[step - 1]
                current = (
                    torch.sqrt(previous_alpha_bar) * predicted_clean
                    + torch.sqrt(1 - previous_alpha_bar) * predicted_noise
                )
            else:
                current = predicted_clean

    return saved_paths


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(81)
    templates = make_direction_templates()
    _, alpha_bars = linear_beta_schedule(NUM_STEPS, beta_end=5e-2)

    for condition, name in enumerate(["left", "right", "up", "down"]):
        save_grayscale_gif(templates[condition : condition + 1], ARTIFACT_DIR / f"clean_{name}.gif")

    noise_rows = save_noise_levels(templates, alpha_bars)
    model, losses = train_model(templates, alpha_bars)
    correct_mse, shuffled_mse = evaluate_condition_shuffle(model, templates, alpha_bars)
    curve_path = ARTIFACT_DIR / "loss_curve.svg"
    save_loss_curve(losses, curve_path)
    denoising_paths = save_denoising_progress(model, templates, alpha_bars)

    metrics = {
        "seed": 83,
        "num_steps": NUM_STEPS,
        "conditions": {"0": "left", "1": "right", "2": "up", "3": "down"},
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "start_loss": losses[0],
        "end_loss": losses[-1],
        "correct_condition_mse": correct_mse,
        "shuffled_condition_mse": shuffled_mse,
        "noise_levels": noise_rows,
        "loss_curve": str(curve_path),
        "denoising_artifacts": denoising_paths,
    }
    metrics_path = ARTIFACT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nmetrics")
    print(json.dumps(metrics, indent=2))
    print("condition shuffle ratio:", shuffled_mse / correct_mse)


if __name__ == "__main__":
    main()
