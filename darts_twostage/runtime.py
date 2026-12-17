"""Device selection and atomic artifacts shared across the two stages."""

import json
import os
from pathlib import Path

import torch


def device_for(spec):
    kind = spec.split(":")[0]
    if kind == "musa":
        try:
            import torch_musa  # noqa: F401  registers the PrivateUse1 backend on older stacks
        except ImportError as e:
            raise RuntimeError("Use the matching Moore Threads PyTorch + torch_musa environment") from e
        if not torch.musa.is_available():
            raise RuntimeError("MUSA is not available. Check musaInfo and GPU visibility.")
        device = torch.device(spec if ":" in spec else "musa:0")
        torch.musa.set_device(device.index)
    elif kind in ("cpu", "cuda"):
        device = torch.device(spec)
    else:
        raise ValueError("Use musa:0, cuda:0 or cpu")
    print(f"torch={torch.__version__} device={device}", flush=True)
    return device


def atomic_save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    else:
        torch.save(obj, tmp)
    os.replace(tmp, path)


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def bind_settings(directory, settings):
    path = directory / "settings.json"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError(f"{directory} already has different settings. Use a new output directory.")
    atomic_save(path, settings)
