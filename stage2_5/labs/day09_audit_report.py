"""Generate the Day 9 CogVideoX L0 source-audit evidence report."""

from pathlib import Path

from stage2_5.labs.day09_pipeline_audit import PipelineAudit


DIFFUSERS_COMMIT = "2dfe4932476aca0837b7b09a36549232416282ed"
REPOSITORY = "https://github.com/huggingface/diffusers"
ARTIFACT_DIR = Path(__file__).parents[1] / "artifacts" / "day09"


def pinned_source(path: str, symbol: str) -> str:
    return f"{REPOSITORY}/blob/{DIFFUSERS_COMMIT}/{path}::{symbol}"


def build_report() -> PipelineAudit:
    return PipelineAudit(
        mode="audit",
        repository=REPOSITORY,
        commit=DIFFUSERS_COMMIT,
        model_id="zai-org/CogVideoX-2b",
        device="Windows 10 / WSL2 Ubuntu 24.04; source audit only; RTX 3060 Laptop 6 GiB available",
        dtype="n/a for audit; planned CogVideoX-2b inference precision is fp16",
        seed=42,
        command="python -m stage2_5.labs.day09_audit_report",
        prompt="A red cube moves slowly from left to right on a white table.",
        component_locations={
            "text_condition": pinned_source(
                "src/diffusers/pipelines/cogvideo/pipeline_cogvideox.py",
                "CogVideoXPipeline._get_t5_prompt_embeds / encode_prompt: "
                "T5Tokenizer -> T5EncoderModel -> prompt_embeds [B,S,D] (2B: S=226, D=4096)",
            ),
            "vae": pinned_source(
                "src/diffusers/models/autoencoders/autoencoder_kl_cogvideox.py",
                "AutoencoderKLCogVideoX.encode / decode; pipeline decode_latents: "
                "video [B,3,49,480,720] <-> latent [B,16,13,60,90] (temporal 4x, spatial 8x)",
            ),
            "transformer": pinned_source(
                "src/diffusers/models/transformers/cogvideox_transformer_3d.py",
                "CogVideoXTransformer3DModel.forward: hidden_states [B,F,C,H,W] + "
                "encoder_hidden_states [B,S,D] -> predicted noise [B,F,C,H,W]",
            ),
            "scheduler": pinned_source(
                "src/diffusers/schedulers/scheduling_ddim_cogvideox.py",
                "CogVideoXDDIMScheduler.set_timesteps / step: "
                "(model_output, timestep, x_t) -> x_(t-1)",
            ),
            "export": pinned_source(
                "src/diffusers/utils/export_utils.py",
                "export_to_video: list[np.ndarray | PIL.Image] + fps -> MP4 path",
            ),
        },
        package_versions={
            "python": "3.12.3",
            "torch": "2.12.1+cu126 (user-provided WSL verification; not used for source audit)",
            "diffusers": "not executed; source inspected at pinned commit",
        },
        notes=(
            "L0 source audit only: no model weights downloaded and no video inference run. "
            "Model revision reviewed: 1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01. "
            "No actual model outputs, runtime or peak VRAM measured. The text-to-video pipeline creates random "
            "latents directly, denoises them, permutes [B,F,C,H,W] to [B,C,F,H,W], decodes with "
            "the VAE, postprocesses frames, and exports them to MP4."
        ),
    )


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    path = ARTIFACT_DIR / "pipeline_audit.json"
    report = build_report()
    report.save(path)
    restored = PipelineAudit.load(path)
    print("report:", path)
    print("mode:", restored.mode)
    print("commit:", restored.commit)
    print("components:", sorted(restored.component_locations))
    print("validation errors:", restored.validate())


if __name__ == "__main__":
    main()
