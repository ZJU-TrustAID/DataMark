"""Select wheels inside the target conda environment. No model is downloaded."""
from __future__ import annotations

import os
import platform
import re
import subprocess
import sys


def driver_cuda() -> tuple[int, int] | None:
    """The driver capability reported by nvidia-smi, not the system toolkit."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") in {"", "-1"}:
        return None
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", result.stdout)
    if not result.returncode and match:
        return int(match[1]), int(match[2])
    return None


def build_for(system: str, machine: str, cuda: tuple[int, int] | None) -> tuple[str, str]:
    """Return the torch release and wheel channel, using PyPI on macOS."""
    if system == "Darwin":
        if machine.lower() != "arm64":
            raise RuntimeError("请使用原生 arm64 Python 和 Conda。Intel Mac 可在 Linux 主机运行真实模型。")
        return "2.8.0", ""
    if system in {"Linux", "Windows"} and machine.lower() in {"x86_64", "amd64"}:
        if cuda and cuda >= (12, 8):
            return "2.8.0", "cu128"
        if cuda and cuda >= (12, 6):
            return "2.8.0", "cu126"
        if cuda and cuda >= (11, 8):
            return "2.7.1", "cu118"
        return "2.8.0", "cpu"
    return "2.8.0", ""


def wheel_args() -> list[str]:
    env = os.environ
    system = platform.system()
    version = env.get("HUB_TORCH_VERSION")
    index = env.get("HUB_TORCH_INDEX_URL")
    if version or index:
        # Explicit settings take priority even on a headless build host.
        version = version or "2.8.0"
        channel = version.partition("+")[2]
    else:
        version, channel = build_for(system, platform.machine(), None if system == "Darwin" else driver_cuda())
        if channel:
            version += "+" + channel
    if not index and channel:
        index = "https://download.pytorch.org/whl/" + channel
    args = ["torch==" + version]
    if index:
        args += ["--index-url", index]
    extra = env.get("HUB_TORCH_EXTRA_INDEX_URL", "https://pypi.org/simple" if index else "")
    if extra:
        args += ["--extra-index-url", extra]
    return args


def pip_install(*args: str) -> None:
    result = subprocess.run([sys.executable, "-I", "-m", "pip", "install",
                             "--disable-pip-version-check", "--no-input", *args])
    if result.returncode:
        raise SystemExit(result.returncode)


def usable_torch() -> bool:
    # Probe in a child so a failed import cannot contaminate the new install.
    probe = """import torch, sys
v = tuple(int(n) for n in torch.__version__.split(".")[:2])
sys.exit(0 if (2, 6) <= v < (3, 0) and (torch.cuda.is_available() or
         (torch.version.cuda is None and sys.argv[1] != 'cuda')) else 1)"""
    target = "cuda" if platform.system() != "Darwin" and driver_cuda() else "cpu"
    return subprocess.run([sys.executable, "-I", "-c", probe, target],
                          capture_output=True).returncode == 0


def main() -> None:
    if os.environ.get("HUB_TORCH_REQUIREMENTS_FILE"):
        pip_install("-r", os.environ["HUB_TORCH_REQUIREMENTS_FILE"])
    elif not (os.environ.get("HUB_TORCH_VERSION") or os.environ.get("HUB_TORCH_INDEX_URL")) and usable_torch():
        print(">>> 复用已安装的 PyTorch")
    else:
        args = wheel_args()
        print(f">>> {platform.system()} {platform.machine()} · 安装 {args[0]}", flush=True)
        pip_install(*args)
    import torch

    cuda = torch.cuda.is_available()
    mps = getattr(torch.backends, "mps", None)
    device = "CUDA" if cuda else "MPS" if mps and mps.is_available() else "CPU"
    print(f">>> PyTorch {torch.__version__} · {device}", flush=True)
    if cuda and not os.environ.get("HUB_REQUIREMENTS_FILE"):
        pip_install("bitsandbytes==0.50.2")
    elif not cuda and driver_cuda():
        print(">>> 检测到 NVIDIA 驱动，PyTorch 未启用 CUDA。请核对驱动、可见设备和 PyTorch 构建。")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ImportError, OSError) as exc:
        raise SystemExit(f"PyTorch 安装失败：{exc}") from exc
