"""Demo: classify 30 sample sensor windows with the pre-trained 1D-CNN.

Run from the repository root:
    python demo/demo.py                           # uses checkpoints/cnn.pt (downloads it if missing)
    python demo/demo.py --checkpoint checkpoints/gru.pt

Outputs (in results/):
    demo_predictions.csv  one row per window: true / predicted activity, confidence
    demo_predictions.png  one example window per activity with its prediction
"""
import argparse
import csv
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402
import utils   # noqa: E402


def ensure_checkpoint(path):
    """Download the released weights if the checkpoint file is not present."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading pre-trained model from {config.PRETRAINED_URL}")
        urllib.request.urlretrieve(config.PRETRAINED_URL, path)
    return path


def plot_examples(X, y, pred, conf, path):
    """One window per activity: total acceleration (x,y,z) over 2.56 s, titled with the prediction.
    Total acc includes gravity, so static postures differ by their offset (phone tilt)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(config.SEQ_LEN) / 50.0
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True)
    for c, ax in enumerate(axes.flat):
        i = np.flatnonzero(y == c)[0]
        for k, ls in zip(range(3), ("-", "--", ":")):
            ax.plot(t, X[i, :, 6 + k], ls, color="black", lw=0.9, label="xyz"[k])
        ok = "correct" if pred[i] == y[i] else "WRONG"
        ax.set_title(f"true {config.CLASSES[y[i]]}\npred {config.CLASSES[pred[i]]} "
                     f"({conf[i]:.0%}, {ok})", fontsize=9)
        ax.set_ylim(-1.5, 2.0)
        ax.tick_params(labelsize=8)
    axes[0, 0].legend(fontsize=7, loc="upper right")
    for ax in axes[1]:
        ax.set_xlabel("time (s)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("total acc (g)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(checkpoint=config.CHECKPOINT_DIR / "cnn.pt", samples=config.DEMO_SAMPLES):
    device = utils.get_device()
    model, ckpt = utils.load_checkpoint(ensure_checkpoint(Path(checkpoint)), device)
    print(f"Loaded {ckpt['model_name']} (subject-wise test acc "
          f"{ckpt['test_metrics']['accuracy']:.4f}) on {device}")

    s = np.load(samples)
    X, y, subj = s["X"], s["y"], s["subject"]
    probs = utils.predict(model, utils.normalize(X, ckpt["mean"], ckpt["std"]), device)
    pred, conf = probs.argmax(1), probs.max(1)

    config.RESULTS_DIR.mkdir(exist_ok=True)
    csv_path = config.RESULTS_DIR / "demo_predictions.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample", "subject", "true", "predicted", "confidence", "correct"])
        for i in range(len(y)):
            w.writerow([i, subj[i], config.CLASSES[y[i]], config.CLASSES[pred[i]],
                        f"{conf[i]:.3f}", bool(pred[i] == y[i])])
    png_path = config.RESULTS_DIR / "demo_predictions.png"
    plot_examples(X, y, pred, conf, png_path)

    print(f"\n{'#':>2}  {'subject':>7}  {'true':<10}  {'predicted':<10}  conf")
    for i in range(len(y)):
        mark = "" if pred[i] == y[i] else "  <- wrong"
        print(f"{i:>2}  {subj[i]:>7}  {config.CLASSES[y[i]]:<10}  "
              f"{config.CLASSES[pred[i]]:<10}  {conf[i]:.2f}{mark}")
    print(f"\n{(pred == y).sum()}/{len(y)} correct on unseen test subjects")
    print(f"Wrote {csv_path}\nWrote {png_path}")
    return pred, conf


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(config.CHECKPOINT_DIR / "cnn.pt"))
    p.add_argument("--samples", default=str(config.DEMO_SAMPLES))
    a = p.parse_args()
    run(a.checkpoint, a.samples)
