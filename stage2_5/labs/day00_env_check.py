"""Check the local PyTorch device before starting Stage 2.5 labs."""

import os
import platform

import torch


def choose_device() -> torch.device:
    requested = os.environ.get("STAGE25_DEVICE")
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        # MPS is opt-in because some PyTorch/macOS combinations abort instead
        # of raising a catchable Python exception. Use STAGE25_DEVICE=mps.
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    device = choose_device()
    x = torch.randn(128, 64, device=device)
    y = x @ x.transpose(-1, -2)

    print(f"python: {platform.python_version()}")
    print(f"torch: {torch.__version__}")
    print(f"device: {device.type}")
    print(f"matrix result shape: {tuple(y.shape)}")
    print(f"finite: {bool(torch.isfinite(y).all().item())}")


if __name__ == "__main__":
    main()
