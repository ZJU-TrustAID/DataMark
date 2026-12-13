"""Compatibility imports for callers of the web service's GPU helpers."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "toolkit"))
from datamark.devices import device_inventory, query_gpus, resolve_runtime_device

__all__ = ["device_inventory", "query_gpus", "resolve_runtime_device"]
