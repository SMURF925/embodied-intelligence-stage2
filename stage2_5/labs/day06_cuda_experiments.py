"""Small CUDA training comparison for Stage 2.5 Day 6."""

import copy
import time

import torch
from torch import nn


def run_mode(name: str, base_model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor) -> None:
    model = copy.deepcopy(base_model).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=name == "fp16")
    use_autocast = name != "fp32"
    dtype = torch.bfloat16 if name == "bf16" else torch.float16

    def step() -> tuple[float, torch.dtype]:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_autocast):
            output = model(inputs)
            loss = nn.functional.mse_loss(output, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        return loss.item(), output.dtype

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    first_loss = 0.0
    last_loss = 0.0
    output_dtype = torch.float32
    for index in range(10):
        last_loss, output_dtype = step()
        if index == 0:
            first_loss = last_loss
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    print(
        {
            "mode": name,
            "output_dtype": str(output_dtype),
            "first_loss": round(first_loss, 6),
            "last_loss": round(last_loss, 6),
            "finite": bool(torch.isfinite(torch.tensor(last_loss))),
            "seconds_per_step": round(seconds / 10, 6),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        }
    )
    del model, optimizer, scaler
    torch.cuda.empty_cache()


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA unavailable; run this exercise in the Windows WSL2 environment.")
        return

    torch.manual_seed(6)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("BF16 supported:", torch.cuda.is_bf16_supported())

    base_model = nn.Sequential(nn.Linear(512, 1024), nn.GELU(), nn.Linear(1024, 256))
    inputs = torch.randn(512, 512, device="cuda")
    targets = torch.randn(512, 256, device="cuda")
    for name in ("fp32", "fp16", "bf16"):
        if name == "bf16" and not torch.cuda.is_bf16_supported():
            print("bf16: skipped (not supported)")
            continue
        run_mode(name, base_model, inputs, targets)


if __name__ == "__main__":
    main()
