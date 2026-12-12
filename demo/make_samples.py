"""Build demo/samples.npz: 5 raw test windows per activity (30 total).

All windows come from the 9 test subjects, whom the model never saw in training.
Run from the repository root:  python demo/make_samples.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402
import utils   # noqa: E402

PER_CLASS = 5

data = utils.load_all()
rng = np.random.default_rng(config.SEED)
idx = np.concatenate([
    rng.choice(np.flatnonzero(data["y_test"] == c), PER_CLASS, replace=False)
    for c in range(config.N_CLASSES)
])
np.savez_compressed(config.DEMO_SAMPLES, X=data["X_test"][idx], y=data["y_test"][idx],
                    subject=data["s_test"][idx], test_index=idx)
print(f"Saved {len(idx)} windows to {config.DEMO_SAMPLES}")
