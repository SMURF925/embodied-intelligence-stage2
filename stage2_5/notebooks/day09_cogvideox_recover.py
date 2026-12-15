"""Recover the ModelScope CogVideoX-2B Day 9 inference on an A10 GPU.

Upload this file to /mnt/workspace, then run:
  python3 /mnt/workspace/day09_cogvideox_recover.py check
  python3 /mnt/workspace/day09_cogvideox_recover.py generate
  python3 /mnt/workspace/day09_cogvideox_recover.py decode

No phase installs packages or downloads weights. The generate and decode phases
are separate so a failed VAE decode does not require another denoising run.
"""

import argparse
import gc
import importlib.metadata
import json
import re
import shutil
import time
from pathlib import Path


DEFAULT_MODEL = Path("/mnt/workspace/model-cache/models/ZhipuAI--CogVideoX-2b/snapshots/master")
DEFAULT_WORKDIR = Path("/mnt/workspace")
PROMPT = "A red cube moves slowly from left to right on a white table."


def output_prefix(workdir, tag):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError("--tag must contain only letters, digits, underscores, or hyphens.")
    return workdir / f"day09_cogvideox_{tag}"


def package_versions():
    versions = {}
    for name in ("torch", "diffusers", "transformers", "modelscope", "imageio", "imageio-ffmpeg"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "missing"
    return versions


def check(model_dir, workdir):
    import torch

    previous_outputs = {}
    for name in (
        "day09_cogvideox_2b.mp4",
        "day09_cogvideox_2b.json",
        "day09_cogvideox_baseline_latents.pt",
        "day09_cogvideox_baseline_recovered.mp4",
    ):
        path = workdir / name
        previous_outputs[name] = path.stat().st_size if path.is_file() else None
    info = {
        "model_dir": str(model_dir),
        "model_index_exists": (model_dir / "model_index.json").is_file(),
        "vae_config_exists": (model_dir / "vae" / "config.json").is_file(),
        "cached_file_count": sum(path.is_file() for path in model_dir.rglob("*")) if model_dir.is_dir() else 0,
        "previous_output_bytes": previous_outputs,
        "workdir_free_gib": round(shutil.disk_usage(workdir).free / 1024**3, 2),
        "cuda_available": torch.cuda.is_available(),
        "packages": package_versions(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["vram_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
    print(json.dumps(info, indent=2))
    return info


def require_ready(info):
    if not info["model_index_exists"] or not info["vae_config_exists"]:
        raise RuntimeError("Cached model missing. Check the snapshot path before downloading anything.")
    if not info["cuda_available"]:
        raise RuntimeError("CUDA GPU not available.")
    if info["packages"]["diffusers"] == "missing":
        raise RuntimeError("Diffusers is not installed in this Python environment.")


def tensor_stats(tensor):
    import torch

    data = tensor.detach().float()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "finite": bool(torch.isfinite(data).all().item()),
        "min": float(data.min().item()),
        "max": float(data.max().item()),
        "mean": float(data.mean().item()),
        "std": float(data.std().item()),
    }


def generate(model_dir, workdir, prompt, seed, steps, tag):
    import torch
    from diffusers import CogVideoXPipeline

    info = check(model_dir, workdir)
    require_ready(info)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    pipe = CogVideoXPipeline.from_pretrained(
        str(model_dir), torch_dtype=torch.float16, low_cpu_mem_usage=True
    )
    pipe.enable_sequential_cpu_offload()
    with torch.inference_mode():
        latents = pipe(
            prompt=prompt,
            num_frames=49,
            num_inference_steps=steps,
            guidance_scale=6.0,
            generator=torch.Generator(device="cuda").manual_seed(seed),
            output_type="latent",
        ).frames
    stats = tensor_stats(latents)
    print("denoised_latents:", json.dumps(stats, indent=2))
    if stats["shape"] != [1, 13, 16, 60, 90] or not stats["finite"]:
        raise RuntimeError("Denoised latent shape or values are invalid; not decoding.")
    payload = {
        "latents": latents.detach().to(device="cpu", dtype=torch.float32),
        "meta": {
            "model_source": "modelscope-cache",
            "model_id": "ZhipuAI/CogVideoX-2b",
            "model_snapshot_path": str(model_dir),
            "model_revision": "master (not pinned)",
            "prompt": prompt,
            "seed": seed,
            "steps": steps,
            "generate_seconds": round(time.monotonic() - start, 2),
            "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            "versions": info["packages"],
            "latent_stats": stats,
        },
    }
    prefix = output_prefix(workdir, tag)
    path = prefix.with_name(f"{prefix.name}_latents.pt")
    torch.save(payload, path)
    print("Saved reusable latents:", path)
    del pipe, latents
    gc.collect()
    torch.cuda.empty_cache()


def decode(model_dir, workdir, tag):
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from diffusers import AutoencoderKLCogVideoX
    from PIL import Image

    info = check(model_dir, workdir)
    require_ready(info)
    prefix = output_prefix(workdir, tag)
    latent_path = prefix.with_name(f"{prefix.name}_latents.pt")
    if not latent_path.is_file():
        raise RuntimeError(f"Missing {latent_path}; run the generate phase first.")
    payload = torch.load(latent_path, map_location="cpu", weights_only=True)
    latents = payload["latents"]
    stats = tensor_stats(latents)
    if stats["shape"] != [1, 13, 16, 60, 90] or not stats["finite"]:
        raise RuntimeError("Saved latent shape or values are invalid.")

    start = time.monotonic()
    vae = AutoencoderKLCogVideoX.from_pretrained(
        str(model_dir), subfolder="vae", torch_dtype=torch.float32, low_cpu_mem_usage=True
    ).eval().to("cuda")
    # Decode the full 49-frame video in tiles to fit the A10's VRAM.
    vae.enable_tiling()
    if vae.config.latent_channels != 16:
        raise RuntimeError("Unexpected VAE latent channel count.")
    # Pipeline latents are [B, F, C, H, W]; the VAE expects [B, C, F, H, W].
    vae_input = latents.permute(0, 2, 1, 3, 4).contiguous().to("cuda")
    vae_input = vae_input / vae.config.scaling_factor
    with torch.inference_mode():
        decoded = vae.decode(vae_input).sample
    decoded_stats = tensor_stats(decoded)
    print("decoded_video:", json.dumps(decoded_stats, indent=2))
    if decoded_stats["shape"] != [1, 3, 49, 480, 720] or not decoded_stats["finite"]:
        raise RuntimeError("Decoded video shape or values are invalid.")

    # Match the pipeline's [-1, 1] -> [0, 255] pixel postprocessing.
    pixels = decoded[0].float().permute(1, 2, 3, 0)
    frames = ((pixels.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu().numpy()
    del decoded, vae_input, vae
    gc.collect()
    torch.cuda.empty_cache()

    frame_indices = (0, len(frames) // 2, len(frames) - 1)
    frame_stats = [
        {
            "index": i,
            "min": int(frames[i].min()),
            "max": int(frames[i].max()),
            "std": round(float(frames[i].std()), 3),
        }
        for i in frame_indices
    ]
    record = {
        **payload["meta"],
        "vae_dtype": "torch.float32",
        "decode_seconds": round(time.monotonic() - start, 2),
        "decoded_stats": decoded_stats,
        "sample_frame_stats": frame_stats,
    }
    diagnostics = prefix.with_name(f"{prefix.name}_diagnostics.json")
    diagnostics.write_text(json.dumps(record, indent=2), encoding="utf-8")
    preview = prefix.with_name(f"{prefix.name}_preview.png")
    Image.fromarray(frames[0]).save(preview)
    print("frame_stats:", json.dumps(frame_stats, indent=2))
    print("Saved diagnostics:", diagnostics)
    print("Saved first-frame preview:", preview)
    if not any(item["std"] > 1 and item["max"] - item["min"] >= 8 for item in frame_stats):
        raise RuntimeError("Decoded frames are nearly uniform; MP4 not written. Inspect diagnostics.")

    output = prefix.with_name(f"{prefix.name}_recovered.mp4")
    with imageio.get_writer(str(output), fps=8, codec="libx264", quality=8) as writer:
        for frame in frames:
            writer.append_data(frame)
    with imageio.get_reader(str(output)) as reader:
        encoded_count = reader.count_frames()
        encoded_first = reader.get_data(0)
        encoded_last = reader.get_data(encoded_count - 1)
    if encoded_count != 49 or encoded_first.shape != (480, 720, 3):
        raise RuntimeError("MP4 frame count or dimensions are invalid.")
    if max(float(np.std(encoded_first)), float(np.std(encoded_last))) <= 1:
        raise RuntimeError("Encoded MP4 frames are nearly uniform.")
    record.update({"output_path": str(output), "output_bytes": output.stat().st_size,
                   "encoded_frame_count": encoded_count, "fps": 8, "valid_nonblank_video": True})
    final_json = prefix.with_name(f"{prefix.name}_recovered.json")
    final_json.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("Validated MP4:", output)
    print("Saved report:", final_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check", "generate", "decode"))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--tag", default="baseline")
    args = parser.parse_args()
    if args.phase == "check":
        check(args.model_dir, args.workdir)
    elif args.phase == "generate":
        generate(args.model_dir, args.workdir, args.prompt, args.seed, args.steps, args.tag)
    else:
        decode(args.model_dir, args.workdir, args.tag)


if __name__ == "__main__":
    main()
