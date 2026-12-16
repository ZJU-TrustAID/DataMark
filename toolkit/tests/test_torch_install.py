"""Exercise wheel selection without accessing the network or importing torch."""
import importlib.util
from pathlib import Path
import sys
import types

import pytest

installer_path = Path(__file__).resolve().parents[1] / "scripts" / "install_torch.py"
spec = importlib.util.spec_from_file_location("install_torch", installer_path)
install = importlib.util.module_from_spec(spec)
spec.loader.exec_module(install)


@pytest.fixture(autouse=True)
def no_env_overrides(monkeypatch):
    for key in ("HUB_TORCH_VERSION", "HUB_TORCH_INDEX_URL", "HUB_TORCH_EXTRA_INDEX_URL",
                "HUB_TORCH_REQUIREMENTS_FILE", "HUB_REQUIREMENTS_FILE", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize("system,machine,driver,version,channel", [
    ("Linux", "x86_64", (13, 0), "2.8.0", "cu128"),
    ("Windows", "AMD64", (12, 7), "2.8.0", "cu126"),
    ("Linux", "x86_64", (12, 4), "2.7.1", "cu118"),
    ("Linux", "x86_64", (11, 8), "2.7.1", "cu118"),
    ("Windows", "AMD64", None, "2.8.0", "cpu"),
    ("Linux", "x86_64", (11, 7), "2.8.0", "cpu"),
    ("Darwin", "arm64", None, "2.8.0", ""),
])
def test_autodetect(monkeypatch, system, machine, driver, version, channel):
    monkeypatch.setattr(install.platform, "system", lambda: system)
    monkeypatch.setattr(install.platform, "machine", lambda: machine)
    monkeypatch.setattr(install, "driver_cuda", lambda: driver)
    result = install.wheel_args()
    if channel:
        assert result[0] == f"torch=={version}+{channel}"
        assert f"https://download.pytorch.org/whl/{channel}" in result
    else:
        assert result == [f"torch=={version}"]


def test_driver_capability_and_hidden_devices(monkeypatch):
    monkeypatch.setattr(install.subprocess, "run", lambda *a, **kw:
                        types.SimpleNamespace(returncode=0, stdout="| CUDA Version: 12.6  |"))
    assert install.driver_cuda() == (12, 6)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert install.driver_cuda() is None


def test_explicit_wheel(monkeypatch):
    monkeypatch.setenv("HUB_TORCH_VERSION", "2.9.0+cpu")
    monkeypatch.setenv("HUB_TORCH_INDEX_URL", "file:///test/wheels")
    monkeypatch.setenv("HUB_TORCH_EXTRA_INDEX_URL", "")
    assert install.wheel_args() == ["torch==2.9.0+cpu", "--index-url", "file:///test/wheels"]


@pytest.mark.parametrize("cuda", [False, True])
def test_reuse_torch_and_only_install_quantization_on_cuda(monkeypatch, cuda):
    torch = types.SimpleNamespace(__version__="2.8.0", cuda=types.SimpleNamespace(is_available=lambda: cuda),
                                  backends=types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(install, "usable_torch", lambda: True)
    monkeypatch.setattr(install, "driver_cuda", lambda: None)
    commands = []
    monkeypatch.setattr(install, "pip_install", lambda *args: commands.append(args))
    install.main()
    assert commands == ([("bitsandbytes==0.50.2",)] if cuda else [])
    monkeypatch.setenv("HUB_TORCH_REQUIREMENTS_FILE", "my-torch.txt")
    install.main()
    assert ("-r", "my-torch.txt") in commands
