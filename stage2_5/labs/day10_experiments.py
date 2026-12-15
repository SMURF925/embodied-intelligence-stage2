"""Day 10 experiments: discover and intervene on toy latent actions."""

import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch import Tensor

from stage2_5.labs.day10_latent_action import (
    assign_codes,
    confusion_matrix,
    intervene,
    kmeans,
    render_square,
    transition_feature,
)


ARTIFACT_DIR = Path(__file__).parents[1] / "artifacts" / "day10"
ARTIFACT_RELATIVE_DIR = Path("stage2_5") / "artifacts" / "day10"
DIRECTION_NAMES = ["up", "down", "left", "right"]
DIRECTIONS = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]])


def make_transition_dataset(
    samples_per_action: int = 100,
    seed: int = 107,
) -> tuple[Tensor, Tensor]:
    """Return transition features and labels; labels are only for evaluation."""
    generator = torch.Generator().manual_seed(seed)
    features = []
    actions = []

    for action, direction in enumerate(DIRECTIONS):
        for _ in range(samples_per_action):
            position = torch.randint(3, 13, (2,), generator=generator)
            frame = render_square(position)
            next_frame = render_square(position + direction)
            features.append(transition_feature(frame, next_frame))
            actions.append(action)

    return torch.stack(features), torch.tensor(actions)


def frame_to_image(frame: Tensor, scale: int = 8) -> Image.Image:
    """Convert one [1,H,W] frame to a nearest-neighbor grayscale image."""
    pixels = frame[0].clamp(0, 1).mul(255).to(torch.uint8).numpy()
    image = Image.fromarray(pixels, mode="L")
    return image.resize(
        (image.width * scale, image.height * scale),
        resample=Image.Resampling.NEAREST,
    )


def save_interventions(centroids: Tensor) -> list[dict[str, object]]:
    """Inject every code at the same position and save the resulting frames."""
    start = torch.tensor([8, 8])
    entries = []
    panels = []

    start_image = frame_to_image(render_square(start))
    panels.append(("start", start_image))
    start_image.save(ARTIFACT_DIR / "start.png")

    for code in range(len(centroids)):
        next_position = intervene(start, code, centroids)
        image = frame_to_image(render_square(next_position))
        path = ARTIFACT_DIR / f"code_{code}.png"
        image.save(path)
        panels.append((f"code {code}", image))
        entries.append(
            {
                "code": code,
                "centroid": centroids[code].tolist(),
                "next_position": next_position.tolist(),
                "artifact": (ARTIFACT_RELATIVE_DIR / path.name).as_posix(),
            }
        )

    label_height = 20
    panel_width, panel_height = panels[0][1].size
    strip = Image.new("L", (panel_width * len(panels), panel_height + label_height), 255)
    draw = ImageDraw.Draw(strip)
    for index, (label, image) in enumerate(panels):
        x = index * panel_width
        strip.paste(image, (x, label_height))
        draw.text((x + 4, 4), label, fill=0)
    strip.save(ARTIFACT_DIR / "interventions.png")

    return entries


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    features, actions = make_transition_dataset()

    # The labels are intentionally not passed to k-means.
    centroids = kmeans(features, num_codes=4, iterations=30, seed=107)
    codes = assign_codes(features, centroids)
    matrix = confusion_matrix(codes, actions, num_codes=4, num_actions=4)
    row_totals = matrix.sum(dim=1)
    purities = matrix.max(dim=1).values.float() / row_totals
    top_actions = matrix.argmax(dim=1)
    interventions = save_interventions(centroids)

    metrics = {
        "seed": 107,
        "samples_per_action": 100,
        "dataset_size": len(features),
        "transition_feature_shape": list(features.shape),
        "action_order": {str(index): name for index, name in enumerate(DIRECTION_NAMES)},
        "centroids": centroids.tolist(),
        "confusion_matrix": matrix.tolist(),
        "purity_by_code": purities.tolist(),
        "code_to_action": top_actions.tolist(),
        "code_to_direction": [DIRECTION_NAMES[action] for action in top_actions.tolist()],
        "interventions": interventions,
        "combined_artifact": (ARTIFACT_RELATIVE_DIR / "interventions.png").as_posix(),
    }
    metrics_path = ARTIFACT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
