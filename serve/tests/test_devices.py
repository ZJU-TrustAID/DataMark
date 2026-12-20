"""GPU selection mirrors the worker's visibility and stays model-free."""
from __future__ import annotations

import pytest

from serve import devices as web_devices
from datamark import devices

def test_web_uses_the_package_selector():
    assert web_devices.resolve_runtime_device is devices.resolve_runtime_device


@pytest.fixture()
def inventory(monkeypatch):
    gpus = [
        {"physical_index": index, "uuid": f"GPU-{index}abc", "name": "NVIDIA L40",
         "memory_total_mb": 46068, "memory_used_mb": used,
         "memory_free_mb": 46068 - used}
        for index, used in [(0, 40000), (2, 45000), (7, 5)]]
    monkeypatch.setattr(devices, "query_gpus", lambda: gpus)
    monkeypatch.setattr(devices, "torch_backend", lambda _: "cuda")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return gpus


def test_auto_resolves_again_for_each_run(inventory):
    first = {"model": {"device": "auto"}}
    devices.resolve_runtime_device(first)
    assert first["model"]["device"] == "cuda:7"
    assert first["device_selection"]["physical_index"] == 7
    inventory[-1]["memory_free_mb"] = 0
    second = {"model": {"device": "auto"}}
    devices.resolve_runtime_device(second)
    assert second["model"]["device"] == "cuda:0"
    assert second["requested_device"] == "auto"


def test_visible_device_reordering_uses_worker_logical_ordinal(inventory):
    runtime = {"cuda_visible_devices": "7,2", "model": {"device": "auto"}}
    devices.resolve_runtime_device(runtime)
    assert runtime["model"]["device"] == "cuda:0"
    assert runtime["device_selection"]["physical_index"] == 7
    assert runtime["device_selection"]["cuda_visible_devices"] == "7,2"
    assert [gpu["physical_index"] for gpu in devices.device_inventory("2,7")["gpus"]] == [2, 7]


def test_inherited_mask_and_uuid_mask_are_respected(inventory, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    assert devices.device_inventory("")["auto_device"] == "cuda:0"
    assert devices.device_inventory("GPU-7abc,GPU-0")["auto_device"] == "cuda:0"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert devices.device_inventory()["auto_device"] == "cpu"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert devices.device_inventory()["auto_device"] == "cpu"  # Explicitly hidden by parent.


@pytest.mark.parametrize("mask", ["", "-1"])
@pytest.mark.parametrize("backend,expected", [("cuda", "cpu"), ("cpu", "cpu"), ("mps", "mps")])
def test_macos_cuda_mask_keeps_only_non_cuda_backends(inventory, monkeypatch, mask, backend, expected):
    monkeypatch.setattr(devices.sys, "platform", "darwin")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setattr(devices, "torch_backend", lambda _: backend)
    for info in (devices.device_inventory(), devices.device_inventory(backend=backend)):
        assert info["gpus"] == []
        assert info["auto_device"] == expected
        assert info["mps"] is (expected == "mps")


def test_invalid_or_duplicate_mask_never_invents_a_worker_ordinal(inventory):
    assert devices.device_inventory("7,99,2")["auto_device"] is None
    assert devices.device_inventory("7,7,2")["auto_device"] is None


def test_auto_without_gpu_falls_back_and_explicit_cpu_never_queries(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(devices, "query_gpus", lambda: [])
    monkeypatch.setattr(devices, "torch_backend", lambda _: "cpu")
    auto = {"model": {"device": "auto", "dtype": "bfloat16"}}
    devices.resolve_runtime_device(auto)
    assert auto["model"] == {"device": "cpu", "dtype": "float32"}
    monkeypatch.setattr(devices, "query_gpus", lambda: pytest.fail("Explicit device queried GPUs"))
    runtime = {"model": {"device": "cpu"}}
    devices.resolve_runtime_device(runtime)
    assert runtime["model"]["device"] == "cpu"


@pytest.mark.parametrize("backend", ["cpu", "mps"])
def test_non_cuda_torch_takes_precedence_over_visible_nvidia_cards(inventory, backend):
    runtime = {"model": {"device": "auto", "dtype": "bfloat16", "finetune": "full",
                         "optimizer": "adamw8bit"}, "versions": {"backend": backend}}
    devices.resolve_runtime_device(runtime)
    assert runtime["model"]["device"] == backend
    assert runtime["model"]["dtype"] == "float32"
    assert runtime["model"]["optimizer"] == "adamw"
    assert devices.device_inventory(backend=backend)["mps"] is (backend == "mps")


def test_invalid_masks_do_not_silently_change_device(inventory):
    runtime = {"model": {"device": "auto"}, "cuda_visible_devices": "7,7"}
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        devices.resolve_runtime_device(runtime)


def test_8bit_full_optimizer_needs_cuda_and_optional_package():
    assert devices.full_optimizer("cuda:1", True) == "adamw8bit"
    assert devices.full_optimizer("cuda:1", False) == "adamw"
    assert devices.full_optimizer("mps", True) == "adamw"
    assert devices.full_optimizer("cpu", True) == "adamw"


def test_dependency_check_inherits_visible_gpus(monkeypatch):
    from serve import server
    import toolkit_server

    for worker in (server, toolkit_server):
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        assert "CUDA_VISIBLE_DEVICES" not in worker.child_env({"cuda_visible_devices": ""})
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,2")
        assert worker.child_env({"cuda_visible_devices": ""})["CUDA_VISIBLE_DEVICES"] == "0,2"
        assert worker.child_env({"cuda_visible_devices": "3"})["CUDA_VISIBLE_DEVICES"] == "3"


@pytest.mark.parametrize("platform,machine,expected", [
    ("darwin", "arm64", "mps"), ("linux", "arm64", "cuda:7"),
])
def test_hardware_only_never_imports_torch(inventory, monkeypatch, platform, machine, expected):
    monkeypatch.setattr(devices.sys, "platform", platform)
    monkeypatch.setattr(devices.platform, "machine", lambda: machine)
    monkeypatch.setattr(devices, "torch_backend", lambda _: pytest.fail("unexpected torch probe"))
    devices.apple_silicon.cache_clear()
    assert devices.device_inventory(hardware_only=True)["auto_device"] == expected
    devices.apple_silicon.cache_clear()


def test_explicit_mps_requires_worker_support(monkeypatch):
    monkeypatch.setattr(devices, "torch_backend", lambda _: "cpu")
    with pytest.raises(ValueError, match="Apple MPS"):
        devices.resolve_runtime_device({"model": {"device": "mps"}})
