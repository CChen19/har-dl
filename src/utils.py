"""Helpers: dataset download/loading, normalization, metrics, plots, checkpoints."""
import json
import os
import pickle
import random
import urllib.request
import zipfile
from io import BytesIO

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import config


# ---------------------------------------------------------------- setup
def set_seed(seed=config.SEED):
    """Seed every RNG we use so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic kernels. cudnn.deterministic alone does not cover every op
    # (e.g. some RNN and cuBLAS paths), so also ask PyTorch for deterministic
    # algorithms. warn_only: ops with no deterministic version warn instead of
    # failing. cuBLAS needs this workspace setting to be deterministic on CUDA.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------- data
def download(url, path):
    """Download url to path with a progress line. Writes to a .part file first,
    so an interrupted download never leaves a truncated file at `path`."""
    def progress(blocks, block_size, total):
        done = blocks * block_size / 1e6
        size = f" / {total / 1e6:.1f}" if total > 0 else ""   # total is -1 if unknown
        print(f"\r  {done:6.1f}{size} MB", end="", flush=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        urllib.request.urlretrieve(url, tmp, reporthook=progress)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)
    print()


def download_dataset(dest=config.DATA_DIR):
    """Download and unpack UCI HAR into data/ (about 60 MB) if it is missing."""
    if (dest / "UCI HAR Dataset" / "train" / "y_train.txt").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "uci_har.zip"
    if not zip_path.exists():
        print(f"Downloading UCI HAR from {config.DATASET_URL}\n"
              "(the UCI server can be slow; see data/README.md for a manual download)")

        download(config.DATASET_URL, zip_path)
    # The UCI archive wraps the real "UCI HAR Dataset.zip" in an outer zip.
    outer = zipfile.ZipFile(zip_path)
    inner_name = next(n for n in outer.namelist() if n.endswith("UCI HAR Dataset.zip"))
    zipfile.ZipFile(BytesIO(outer.read(inner_name))).extractall(dest)
    zip_path.unlink()
    print(f"Saved to {dest / 'UCI HAR Dataset'}")


def load_split(split, root=config.DATASET_DIR):
    """Return raw windows X (N,128,9), labels y (N,) in 0..5, subjects s (N,),
    and the 561 hand-crafted features F (N,561) for split 'train' or 'test'."""
    d = root / split
    X = np.stack(
        [np.loadtxt(d / "Inertial Signals" / f"{ch}_{split}.txt", dtype=np.float32)
         for ch in config.CHANNELS],
        axis=-1,
    )
    y = np.loadtxt(d / f"y_{split}.txt", dtype=np.int64) - 1      # 1..6 -> 0..5
    s = np.loadtxt(d / f"subject_{split}.txt", dtype=np.int64)
    F = np.loadtxt(d / f"X_{split}.txt", dtype=np.float32)
    return X, y, s, F


def load_all():
    """Load both splits, caching them as one .npz so later runs start fast."""
    cache = config.DATA_DIR / "har_cache.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    download_dataset()
    out = {}
    for split in ("train", "test"):
        X, y, s, F = load_split(split)
        out.update({f"X_{split}": X, f"y_{split}": y, f"s_{split}": s, f"F_{split}": F})
    np.savez_compressed(cache, **out)
    return out


def channel_stats(X):
    """Per-channel mean/std over all windows and time steps (training data only)."""
    mean = X.mean(axis=(0, 1)).astype(np.float32)
    std = X.std(axis=(0, 1)).astype(np.float32) + 1e-8
    return mean, std


def normalize(X, mean, std):
    return ((X - mean) / std).astype(np.float32)


def make_loader(X, y, batch_size=config.BATCH_SIZE, shuffle=False):
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    g = torch.Generator().manual_seed(config.SEED)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g)


# -------------------------------------------------------------- metrics
def compute_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class_f1": dict(zip(config.CLASSES,
                                 map(float, f1_score(y_true, y_pred, average=None)))),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


@torch.no_grad()
def predict(model, X, device, batch_size=512):
    """Return class probabilities (N,6) for already-normalized windows X."""
    model.eval()
    probs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        probs.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(probs)


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def plot_confusion(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(norm, cmap="Greys", vmin=0, vmax=1)
    ticks = range(config.N_CLASSES)
    ax.set_xticks(ticks, config.CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(ticks, config.CLASSES, fontsize=8)
    for i in ticks:
        for j in ticks:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------- checkpoints
def save_checkpoint(path, model_name, model, mean, std, metrics):
    """Save weights plus everything needed to rebuild and use the model.

    Only tensors and plain Python types (dict, list, str, float, int, bool) are
    stored, so the file loads with torch.load(..., weights_only=True), which
    cannot run code hidden in a downloaded checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": model_name,
        "model_kwargs": dict(config.MODELS[model_name]),
        "state_dict": model.state_dict(),
        "mean": torch.as_tensor(np.asarray(mean, dtype=np.float32)),
        "std": torch.as_tensor(np.asarray(std, dtype=np.float32)),
        "classes": list(config.CLASSES),
        "channels": list(config.CHANNELS),
        "test_metrics": {k: float(v) for k, v in metrics.items()},
    }, path)


def load_checkpoint(path, device="cpu"):
    """Rebuild a model from a checkpoint. Returns (model, checkpoint dict).

    Loads with weights_only=True, so only tensors and plain data are accepted.
    ckpt["mean"] / ckpt["std"] are returned as float32 NumPy arrays."""
    from model import build_model

    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except pickle.UnpicklingError as e:
        raise RuntimeError(
            f"{path} is in the old (v1.0) checkpoint format, which stores NumPy "
            "arrays and cannot be loaded safely. If you trust the file, convert "
            f"it once with:  python tools/convert_checkpoint.py {path}"
        ) from e
    ckpt["mean"] = ckpt["mean"].cpu().numpy()
    ckpt["std"] = ckpt["std"].cpu().numpy()
    model = build_model(ckpt["model_name"], **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
