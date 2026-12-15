"""Run one pinned CogVideoX-2B text-to-video inference on a CUDA machine.

The default invocation only checks the environment. No model is downloaded
until --run is passed. Outputs and the Hugging Face cache stay on the D drive.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import sys
import time
from pathlib import Path


MODEL_ID = "zai-org/CogVideoX-2b"
MODEL_REVISION = "1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01"
PROMPT = "A red cube moves slowly from left to right on a white table."
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT.parent / "hf-cache"
DEFAULT_OUTPUT = ROOT / "stage2_5" / "artifacts" / "day09" / "cogvideox_2b.mp4"
REQUIRED = ("torch", "diffusers", "transformers", "accelerate", "sentencepiece", "imageio-ffmpeg")
GIB = 1024**3


def available_memory_gib() -> float | None:
    """Read Linux's available RAM, including reclaimable caches, in GiB."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / GIB
    except OSError:
        pass
    return None


def preflight(cache_dir: Path, min_ram_gib: float) -> list[str]:
    """Report dependencies and resources without downloading model weights."""
    problems = []
    for package in REQUIRED:
        try:
            print(f"{package}: {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            problems.append(f"missing Python package: {package}")

    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            print(f"GPU: {props.name}; VRAM: {props.total_memory / GIB:.1f} GiB")
        else:
            problems.append("CUDA is unavailable in this Python environment")
    except ImportError:
        pass  # Already reported above.

    available = available_memory_gib()
    print(f"WSL available RAM: {available:.1f} GiB" if available is not None else "WSL RAM: unknown")
    if available is not None and available < min_ram_gib:
        problems.append(f"available RAM {available:.1f} GiB < {min_ram_gib:g} GiB loading guard")

    disk_path = next((parent for parent in (cache_dir, *cache_dir.parents) if parent.exists()), None)
    if disk_path is None:
        problems.append(f"cache parent does not exist: {cache_dir}")
    else:
        free = shutil.disk_usage(disk_path).free / GIB
        print(f"model cache: {cache_dir}; free disk: {free:.1f} GiB")
        if free < 20:
            problems.append("less than 20 GiB free on the model cache volume")
    return problems


def run(args: argparse.Namespace) -> None:
    """Load fp16 weights, offload modules, generate 49 frames, export MP4 and JSON."""
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(args.cache_dir))
    import torch
    from diffusers import CogVideoXPipeline
    from diffusers.utils import export_to_video

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    print(f"Loading {MODEL_ID}@{MODEL_REVISION} (cache: {args.cache_dir})", flush=True)
    pipe = CogVideoXPipeline.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        torch_dtype=torch.float16,
        cache_dir=str(args.cache_dir),
        low_cpu_mem_usage=True,
    )
    # Do not call pipe.to('cuda'): sequential offload moves one submodule at a time.
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    print("Weights loaded; generating 49 frames at 720x480.", flush=True)
    with torch.inference_mode():
        frames = pipe(
            prompt=args.prompt,
            num_frames=49,
            num_inference_steps=args.steps,
            guidance_scale=6.0,
            generator=torch.Generator(device="cuda").manual_seed(args.seed),
        ).frames[0]
    if len(frames) != 49 or frames[0].size != (720, 480):
        raise RuntimeError(f"Unexpected video: {len(frames)} frames; first frame {frames[0].size}")
    export_to_video(frames, str(args.output), fps=8)
    if not args.output.exists() or args.output.stat().st_size == 0:
        raise RuntimeError("MP4 export produced no file")
    result = {
        "mode": "inference",
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "prompt": args.prompt,
        "seed": args.seed,
        "num_inference_steps": args.steps,
        "frame_count": len(frames),
        "width": frames[0].width,
        "height": frames[0].height,
        "fps": 8,
        "output_path": str(args.output),
        "output_bytes": args.output.stat().st_size,
        "runtime_seconds": round(time.monotonic() - started, 1),
        "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / GIB, 3),
        "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 3),
        "torch": torch.__version__,
        "diffusers": importlib.metadata.version("diffusers"),
        "device": torch.cuda.get_device_name(0),
    }
    record = args.output.with_suffix(".json")
    record.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print(f"Evidence JSON: {record}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="download weights and run real inference")
    parser.add_argument("--allow-low-ram", action="store_true", help="override the RAM loading guard")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=10, help="smoke run; use 50 for better quality")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    problems = preflight(args.cache_dir, 10.0)
    for problem in problems:
        print(f"BLOCKER: {problem}", file=sys.stderr)
    if problems:
        if not args.run:
            print("No weights downloaded. Resolve blockers before using --run.")
            return 0
        permitted = args.allow_low_ram and all("available RAM" in p for p in problems)
        if not permitted:
            return 2
        print("Continuing despite low RAM; WSL may run out of memory.", file=sys.stderr)
    if not args.run:
        print("Preflight passed. No weights downloaded; add --run for inference.")
        return 0
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
