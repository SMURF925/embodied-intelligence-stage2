"""Run one LIBERO task with the pinned Cosmos Policy evaluation code.

Upload this file to /mnt/workspace/cosmos_libero_one_task.py and run it from
/mnt/workspace/cosmos-policy with that repository's Python 3.10 environment.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path


WORKSPACE = Path("/mnt/workspace")
CHECKPOINT_DIR = WORKSPACE / "cosmos-policy-checkpoint"
CHECKPOINT = CHECKPOINT_DIR / "Cosmos-Policy-LIBERO-Predict2-2B.pt"
STATS = CHECKPOINT_DIR / "libero_dataset_statistics.json"
EMBEDDINGS = CHECKPOINT_DIR / "libero_t5_embeddings.pkl"
TOKENIZER = (
    WORKSPACE
    / "model-cache/models/nv-community--Cosmos-Predict2-2B-Video2World"
    / "snapshots/master/tokenizer/tokenizer.pth"
)
CONFIG_NAME = "cosmos_predict2_2b_480p_libero__inference_only"
BASE_MODEL_URI = "hf://nvidia/Cosmos-Predict2-2B-Video2World/model-480p-16fps.pt"


def check_files() -> None:
    for path in (CHECKPOINT, STATS, EMBEDDINGS, TOKENIZER):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty: {path}")
        print(f"FILE_OK {path} ({path.stat().st_size} bytes)", flush=True)


def configure_local_paths() -> None:
    repo_path = str(WORKSPACE / "cosmos-policy")
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)
    os.environ["LIBERO_CONFIG_PATH"] = str(WORKSPACE / "libero-config")
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    os.environ["HF_HUB_OFFLINE"] = "1"

    # Config registration mentions other experiments. Avoid network access there;
    # the active LIBERO checkpoint is supplied explicitly to the model loader.
    from cosmos_policy._src.imaginaire.utils import checkpoint_db

    def local_hf_path(uri: str) -> str:
        if uri.endswith("/tokenizer/tokenizer.pth"):
            return str(TOKENIZER)
        if uri == BASE_MODEL_URI:
            return str(CHECKPOINT)
        return uri

    checkpoint_db.get_checkpoint_by_hf = local_hf_path


def make_eval_config(mode: str, episodes: int, task_id: int):
    from cosmos_policy.experiments.robot.libero.run_libero_eval import PolicyEvalConfig

    return PolicyEvalConfig(
        config=CONFIG_NAME,
        ckpt_path=str(CHECKPOINT),
        config_file="cosmos_policy/config/config.py",
        dataset_stats_path=str(STATS),
        t5_text_embeddings_path=str(EMBEDDINGS),
        task_suite_name="libero_10",
        num_trials_per_task=episodes,
        initial_states_path="DEFAULT",
        use_wrist_image=True,
        use_proprio=True,
        normalize_proprio=True,
        unnormalize_actions=True,
        trained_with_image_aug=True,
        chunk_size=16,
        num_open_loop_steps=16,
        flip_images=True,
        num_denoising_steps_action=5,
        deterministic=True,
        seed=195,
        randomize_seed=False,
        use_parallel_inference=False,
        use_wandb=False,
        local_log_dir=str(WORKSPACE / "cosmos-policy-one-task"),
        run_id_note=f"task{task_id}-{mode}-n{episodes}",
    )


def preflight(task_id: int, episodes: int) -> None:
    from libero.libero import benchmark

    task_suite = benchmark.get_benchmark_dict()["libero_10"]()
    task = task_suite.get_task(task_id)
    with EMBEDDINGS.open("rb") as stream:
        cached_embeddings = pickle.load(stream)
    if task.language not in cached_embeddings:
        raise KeyError(f"Task text missing from T5 cache: {task.language!r}")
    initial_state_count = len(task_suite.get_task_init_states(task_id))
    if episodes > initial_state_count:
        raise ValueError(f"Requested {episodes} episodes, only {initial_state_count} initial states")
    print(f"SOURCE_TASK_ID {task_id}; TASK_TEXT_OK {task.language}", flush=True)
    print(f"INIT_STATES {initial_state_count}", flush=True)
    print("CPU_PREFLIGHT_OK (model configuration is checked on GPU)", flush=True)


def evaluate(mode: str, episodes: int, selected_task_id: int) -> None:
    import torch
    from libero.libero import benchmark
    from cosmos_policy.experiments.robot.libero import run_libero_eval as evaluation

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for chunk/episode mode")

    original_benchmarks = benchmark.get_benchmark_dict()
    original_suite = original_benchmarks["libero_10"]

    class SelectedTaskOnly:
        n_tasks = 1

        def __init__(self):
            self.suite = original_suite()

        def get_task(self, task_id):
            if task_id != 0:
                raise IndexError(task_id)
            return self.suite.get_task(selected_task_id)

        def get_task_init_states(self, task_id):
            if task_id != 0:
                raise IndexError(task_id)
            return self.suite.get_task_init_states(selected_task_id)

    benchmark.get_benchmark_dict = lambda: {
        **original_benchmarks,
        "libero_10": SelectedTaskOnly,
    }
    if mode == "chunk":
        # The official episode loop adds 10 stabilization steps to this limit.
        evaluation.TASK_MAX_STEPS[evaluation.TaskSuite.LIBERO_10] = 16

    print(
        f"MODE {mode}; SOURCE_TASK_ID {selected_task_id}; TASKS 1; "
        f"EPISODES_PER_TASK {episodes}; "
        f"DEFAULT_INIT_STATE_INDICES 0..{episodes - 1}",
        flush=True,
    )
    success_rate = evaluation.eval_libero(make_eval_config(mode, episodes, selected_task_id))
    print(f"FINISHED {mode}; SUCCESS_RATE {success_rate}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "chunk", "episode"))
    parser.add_argument(
        "--task-id",
        type=int,
        default=0,
        help="LIBERO-10 source task index (0-9)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of distinct default initial states for the selected task (1-50)",
    )
    args = parser.parse_args()
    if not 0 <= args.task_id <= 9:
        parser.error("--task-id must be between 0 and 9")
    if not 1 <= args.episodes <= 50:
        parser.error("--episodes must be between 1 and 50")
    if args.mode == "chunk" and args.episodes != 1:
        parser.error("chunk mode supports only one truncated episode")

    check_files()
    configure_local_paths()
    if args.mode == "preflight":
        preflight(args.task_id, args.episodes)
    else:
        evaluate(args.mode, args.episodes, args.task_id)


if __name__ == "__main__":
    main()
