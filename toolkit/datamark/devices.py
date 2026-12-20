"""Select a visible CUDA device, Apple MPS or CPU without loading model weights."""
from __future__ import annotations

import csv
import importlib.util
import io
from functools import lru_cache
import os
import platform
import subprocess
import sys
import time


@lru_cache(maxsize=1)
def apple_silicon() -> bool:
    """Hardware hint only. Check PyTorch MPS in the model process."""
    if platform.machine().lower() == "arm64":
        return True
    # Python under Rosetta reports x86_64 on Apple Silicon.
    try:
        result = subprocess.run(
            ["/usr/sbin/sysctl", "-in", "sysctl.proc_translated"],
            capture_output=True, text=True, timeout=1, check=True,
        )
        return result.stdout.strip() == "1"
    except (OSError, subprocess.SubprocessError):
        return False


def query_gpus() -> list[dict]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False)
    except FileNotFoundError:
        return []
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, result.args)
    gpus = []
    for parts in csv.reader(io.StringIO(result.stdout)):
        if len(parts) != 5:
            continue
        index, uuid, name, used, total = (part.strip() for part in parts)
        try:
            index, used, total = int(index), int(used), int(total)
        except ValueError:
            continue
        gpus.append({"physical_index": index, "uuid": uuid, "name": name,
                     "memory_used_mb": used, "memory_total_mb": total,
                     "memory_free_mb": max(0, total - used)})
    return sorted(gpus, key=lambda gpu: gpu["physical_index"])


def torch_backend(mask: str | None = None) -> str:
    """Probe PyTorch in a separate interpreter to avoid a CUDA context in the web process."""
    env = os.environ.copy()
    if mask:
        env["CUDA_VISIBLE_DEVICES"] = mask
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import torch; print('cuda' if torch.cuda.is_available() "
             "else 'mps' if torch.backends.mps.is_available() else 'cpu')"],
            env=env, capture_output=True, text=True, timeout=30, check=True)
        return result.stdout.strip().splitlines()[-1]
    except (OSError, IndexError, subprocess.SubprocessError):
        return "cpu"


def full_optimizer(device: str, quant: bool | None = None) -> str:
    """CUDA workers with the optional low-memory optimizer can use AdamW8bit."""
    if device.startswith("cuda"):
        if quant is None:
            quant = importlib.util.find_spec("bitsandbytes") is not None
        if quant:
            return "adamw8bit"
    return "adamw"


def device_inventory(visible_devices: str | None = None, *, backend: str | None = None,
                     hardware_only: bool = False) -> dict:
    """Expose worker ordinals after CUDA_VISIBLE_DEVICES filtering/reordering.

    An empty override inherits the service's mask, matching child_env(). UUID
    masks inherited from an administrator are supported as well as indices.
    """
    override = (visible_devices or "").strip()
    mask = (override or os.environ.get("CUDA_VISIBLE_DEVICES", "")).strip()
    masked = bool(override) or "CUDA_VISIBLE_DEVICES" in os.environ
    if hardware_only and sys.platform == "darwin":
        mps = apple_silicon()
        return {"gpus": [], "mps": mps, "auto_device": "mps" if mps else "cpu",
                "cuda_visible_devices": mask}
    if masked and mask in {"", "-1"}:
        # Hiding CUDA devices must not hide Apple MPS or expose physical GPUs.
        mps = sys.platform == "darwin" and (backend or torch_backend(override)) == "mps"
        return {"gpus": [], "auto_device": "mps" if mps else "cpu",
                "cuda_visible_devices": mask, "mps": mps}
    try:
        physical = [] if sys.platform == "darwin" else query_gpus()
    except (OSError, subprocess.SubprocessError):
        if hardware_only:
            return {"gpus": [], "mps": False, "auto_device": None, "warning": "probe_failed"}
        physical = []
    if hardware_only:
        backend = "cuda" if physical else "cpu"
    if masked:
        chosen = []
        for item in mask.split(","):
            item = item.strip()
            match = next((gpu for gpu in physical
                          if str(gpu["physical_index"]) == item
                          or gpu["uuid"] == item
                          or item.startswith("GPU-") and gpu["uuid"].startswith(item)), None)
            if match is None or match in chosen:
                # Do not invent ordinals after an invalid/duplicate mask entry.
                # CUDA may stop enumerating at that point.
                return {"gpus": [], "auto_device": None, "cuda_visible_devices": mask,
                        "error": "CUDA_VISIBLE_DEVICES 含不可用或重复的 GPU 编号，请检查可见设备配置。"}
            chosen.append(match)
    else:
        chosen = physical
    if backend is None:
        backend = torch_backend(override) if physical or sys.platform == "darwin" else "cpu"
    if backend != "cuda":
        return {"gpus": [], "auto_device": backend, "cuda_visible_devices": mask,
                "mps": backend == "mps", "warning": "cuda_unavailable" if physical else None}
    gpus = [{**gpu, "index": index if masked else gpu["physical_index"],
             "device": f"cuda:{index if masked else gpu['physical_index']}"}
            for index, gpu in enumerate(chosen)]
    best = max(gpus, key=lambda gpu: (gpu["memory_free_mb"], -gpu["index"]), default=None)
    result = {"gpus": gpus, "auto_device": best["device"] if best else None,
              "cuda_visible_devices": mask}
    if best is None:
        result["error"] = "未查询到可见 GPU；请检查 nvidia-smi 和 CUDA_VISIBLE_DEVICES，或手动选择 cpu。"
    return result


def resolve_runtime_device(runtime: dict) -> None:
    """Resolve auto immediately before a job starts; retain reproducibility."""
    model = runtime["model"]
    requested = model.get("device", "cpu")
    runtime["requested_device"] = requested
    versions = runtime.get("versions", {})
    backend = versions.get("backend")
    if requested == "mps" and not backend:
        backend = torch_backend(runtime.get("cuda_visible_devices"))
    if requested == "auto":
        visible = runtime.get("cuda_visible_devices")
        inventory = device_inventory(visible, backend=backend) if backend else device_inventory(visible)
        device = inventory["auto_device"]
        if device is None:
            raise ValueError(inventory["error"])
        model["device"] = device
        if device.startswith("cuda"):
            selected = next(gpu for gpu in inventory["gpus"] if gpu["device"] == device)
            runtime["device_selection"] = {**selected, "selected_at": time.time(),
                                           "cuda_visible_devices": inventory["cuda_visible_devices"]}
        else:
            model["dtype"] = "float32"
    elif backend and requested.startswith("cuda") and backend != "cuda":
        raise ValueError("当前 Python 环境无法使用 CUDA，请检查驱动和 PyTorch 版本或选择 cpu。")
    elif backend and requested == "mps" and backend != "mps":
        raise ValueError("当前 Python 环境无法使用 Apple MPS，请选择 cpu。")
    if model.get("finetune") == "full" and "optimizer" in model:
        if model["optimizer"] == "adamw8bit" or "python" in runtime:
            model["optimizer"] = full_optimizer(model["device"], versions.get("quant"))
