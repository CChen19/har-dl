"""Convert a v1.0 checkpoint (NumPy mean/std) to the safe v1.1 format.

v1.0 checkpoints store the normalization mean/std as NumPy arrays, so they can
only be read with torch.load(..., weights_only=False), which runs arbitrary
pickled code. Only convert files you trust (e.g. ones you trained yourself).

Usage (from the repository root):
    python tools/convert_checkpoint.py checkpoints/cnn.pt [checkpoints/gru.pt ...]

Each file is rewritten in place; the original is kept as <name>.v1.0.bak.
Note: a v1.0 gru.pt converts fine but was trained with the old GRU head
(out[:, -1]); retrain it for results that match the current model code.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import torch


def convert(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt["mean"], torch.Tensor):
        print(f"{path}: already in the new format, skipped")
        return
    new = {
        "model_name": str(ckpt["model_name"]),
        "model_kwargs": dict(ckpt["model_kwargs"]),
        "state_dict": ckpt["state_dict"],
        "mean": torch.as_tensor(np.asarray(ckpt["mean"], dtype=np.float32)),
        "std": torch.as_tensor(np.asarray(ckpt["std"], dtype=np.float32)),
        "classes": list(ckpt["classes"]),
        "channels": list(ckpt["channels"]),
        "test_metrics": {k: float(v) for k, v in ckpt["test_metrics"].items()},
    }
    backup = path.with_name(path.name + ".v1.0.bak")
    shutil.copy2(path, backup)
    torch.save(new, path)
    torch.load(path, map_location="cpu", weights_only=True)   # check it loads safely
    print(f"{path}: converted (backup: {backup})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in sys.argv[1:]:
        convert(Path(p))
