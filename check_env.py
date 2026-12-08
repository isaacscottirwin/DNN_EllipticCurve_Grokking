"""Report the environment and verify basic PyTorch computation and autograd."""

import json
import platform
import subprocess

import numpy as np
import torch
from torch import nn

from utils import get_device


def get_gpu_name(device):
    """Get the selected GPU name when the platform exposes it."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        try:
            output = subprocess.check_output(
                ["system_profiler", "SPDisplaysDataType", "-json"], text=True
            )
            displays = json.loads(output)["SPDisplaysDataType"]
            return displays[0].get("sppci_model", "Apple GPU")
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError, IndexError):
            return "Apple GPU (name unavailable)"
    return "N/A (CPU selected)"


def main():
    device = get_device()
    os_version = platform.mac_ver()[0] if platform.system() == "Darwin" else platform.release()
    print(f"Operating system: {platform.system()} {os_version}")
    print(f"Processor architecture: {platform.machine()}")
    print(f"Python version: {platform.python_version()}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"NumPy version: {np.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version (PyTorch build): {torch.version.cuda or 'N/A'}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print(f"Selected computing device: {device}")
    print(f"GPU name: {get_gpu_name(device)}")

    matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    product = matrix @ matrix
    expected = torch.tensor([[7.0, 10.0], [15.0, 22.0]], device=device)
    torch.testing.assert_close(product, expected)
    print(f"Matrix multiplication: PASS ({product.cpu().tolist()})")

    network = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1)).to(device)
    inputs = torch.ones(3, 4).to(device)
    targets = torch.ones(3, 1).to(device)
    loss = nn.functional.mse_loss(network(inputs), targets)
    loss.backward()
    if not torch.isfinite(loss).item():
        raise RuntimeError("Non-finite loss")
    for parameter in network.parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all().item():
            raise RuntimeError("Missing or non-finite gradient")
    print("Neural network forward/backward: PASS (finite loss and gradients)")


if __name__ == "__main__":
    main()
