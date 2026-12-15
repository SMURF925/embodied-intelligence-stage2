"""Complete, runnable API examples for Stage 2.5 Days 3-15.

Run one day with:
    python -m stage2_5.labs.api_warmups 3
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F


def day03() -> dict[str, object]:
    positions = torch.arange(3)
    pair_angles = torch.tensor([[0.0, 0.5], [1.0, 1.5], [2.0, 2.5]])
    repeated = torch.repeat_interleave(pair_angles, repeats=2, dim=-1)
    old_cache = torch.zeros(1, 2, 3, 4)
    new_cache = torch.ones(1, 2, 1, 4)
    combined = torch.cat([old_cache, new_cache], dim=-2)
    return {
        "positions": positions.tolist(),
        "repeat_shape": tuple(repeated.shape),
        "cache_shape": tuple(combined.shape),
    }


def day04() -> dict[str, object]:
    data = "你好 BPE".encode("utf-8")
    tokens = list(data)
    pairs = Counter(zip(tokens, tokens[1:]))
    most_common = pairs.most_common(1)[0]
    return {"byte_count": len(tokens), "first_bytes": tokens[:4], "top_pair": most_common}


def day05() -> dict[str, object]:
    embedding = nn.Embedding(num_embeddings=20, embedding_dim=8)
    token_ids = torch.tensor([[1, 2, 3]])
    hidden = embedding(token_ids)
    layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 20)])
    logits = layers[1](torch.relu(layers[0](hidden)))
    loss = F.cross_entropy(logits.reshape(-1, 20), token_ids.reshape(-1))
    sample = torch.multinomial(torch.softmax(logits[:, -1], dim=-1), 1)
    extended = torch.cat([token_ids, sample], dim=1)
    return {
        "hidden": tuple(hidden.shape),
        "loss": float(loss.detach()),
        "extended": extended.tolist(),
    }


def day06() -> dict[str, object]:
    model = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4), nn.Linear(4, 1))
    loss = model(torch.randn(5, 3)).square().mean()
    loss.backward()
    before = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
    names = [name for name, _ in model.named_parameters()]
    return {"parameter_names": names, "grad_norm_before_clip": float(before)}


def day07() -> dict[str, object]:
    video = torch.randn(2, 3, 4, 8, 8)  # [B,C,T,H,W]
    patches = video.reshape(2, 3, 2, 2, 4, 2, 4, 2)
    reordered = patches.permute(0, 2, 4, 6, 1, 3, 5, 7)
    encoded = nn.Conv3d(3, 6, kernel_size=3, padding=1)(video)
    return {
        "video": tuple(video.shape),
        "patch_axes": tuple(reordered.shape),
        "conv3d": tuple(encoded.shape),
    }


def day08() -> dict[str, object]:
    betas = torch.linspace(0.01, 0.1, 5)
    alpha_bars = torch.cumprod(1.0 - betas, dim=0)
    timesteps = torch.tensor([0, 3])
    selected = alpha_bars[timesteps].reshape(2, 1, 1, 1, 1)
    conditions = torch.tensor([10, 20, 30, 40])
    shuffled = conditions[torch.randperm(len(conditions))]
    return {"alpha_bars": alpha_bars.tolist(), "selected": tuple(selected.shape), "shuffled": shuffled.tolist()}


@dataclass
class AuditExample:
    model: str
    input_shape: list[int]


def day09() -> dict[str, object]:
    record = AuditExample(model="example-model", input_shape=[1, 3, 8, 64, 64])
    text = json.dumps(asdict(record), ensure_ascii=False)
    restored = json.loads(text)
    return {"json": text, "restored_model": restored["model"]}


def day10() -> dict[str, object]:
    rows, columns = torch.meshgrid(torch.arange(3), torch.arange(4), indexing="ij")
    points = torch.tensor([[0.1, 0.2], [1.8, 0.1], [0.2, 1.9]])
    centers = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    distances = torch.cdist(points, centers)
    codes = distances.argmin(dim=1)
    counts = torch.bincount(codes, minlength=3)
    return {"grid": tuple(rows.shape), "codes": codes.tolist(), "counts": counts.tolist()}


def day11() -> dict[str, object]:
    source = nn.Linear(3, 2)
    target = nn.Linear(3, 2)
    target.load_state_dict(source.state_dict())
    with torch.no_grad():
        output = target(torch.ones(1, 3))
    equal = all(torch.equal(a, b) for a, b in zip(source.parameters(), target.parameters()))
    independent = all(a.data_ptr() != b.data_ptr() for a, b in zip(source.parameters(), target.parameters()))
    return {"output": output.tolist(), "equal": equal, "independent": independent}


def day12() -> dict[str, object]:
    actions = torch.tensor([-1.2, -0.2, 0.7, 1.4]).clamp(-1.0, 1.0)
    bins = torch.floor((actions + 1.0) / 0.5).long().clamp(max=3)
    matrix = torch.tensor([[1.0, 1.0], [1.0, -1.0]]) / (2.0**0.5)
    coefficients = matrix @ torch.tensor([2.0, 0.0])
    flow_input = torch.cat([torch.zeros(1, 2), torch.ones(1, 3)], dim=1)
    return {"bins": bins.tolist(), "dct_like": coefficients.tolist(), "flow_input": tuple(flow_input.shape)}


def day13() -> dict[str, object]:
    torch.manual_seed(13)
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.rand(8, 2)
    target = x[:, :1] - x[:, 1:]
    permutation = torch.randperm(len(x))
    loss = F.mse_loss(model(x), target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return {"loss": float(loss.detach()), "permutation": permutation.tolist()}


@dataclass
class Choice:
    action: float
    score: float


def day14() -> dict[str, object]:
    actions = torch.tensor([-2.0, -0.5, 0.8, 2.0])
    safe_actions = actions.clamp(-1.0, 1.0)
    scores = -torch.relu((safe_actions - 0.8).abs())
    best = int(scores.argmax())
    choice = Choice(action=float(safe_actions[best]), score=float(scores[best]))
    return asdict(choice)


def day15() -> dict[str, object]:
    report_path = Path("stage2_5/artifacts/day15/baseline_report.json")
    payload = {"evidence_level": "L0-audit", "path": str(report_path)}
    encoded = json.dumps(payload, indent=2)
    return {"path_parent": str(report_path.parent), "json_lines": len(encoded.splitlines())}


WARMUPS: dict[int, Callable[[], dict[str, object]]] = {
    3: day03,
    4: day04,
    5: day05,
    6: day06,
    7: day07,
    8: day08,
    9: day09,
    10: day10,
    11: day11,
    12: day12,
    13: day13,
    14: day14,
    15: day15,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one day's complete API examples")
    parser.add_argument("day", type=int, choices=sorted(WARMUPS))
    args = parser.parse_args()
    print(f"Day {args.day} API warm-up")
    for name, value in WARMUPS[args.day]().items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
