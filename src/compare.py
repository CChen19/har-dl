"""Compare the released HAR checkpoints on the same windows using CPU inference."""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

import config
import utils


def load_windows(split):
    if split == "demo":
        with np.load(config.DEMO_SAMPLES) as data:
            return data["X"], data["y"], data["subject"]
    utils.download_dataset()
    windows, labels, subjects, _ = utils.load_split("test")
    return windows, labels, subjects


def compare(split, output):
    windows, labels, subjects = load_windows(split)
    predictions = {}
    confidence = {}
    for name in config.MODELS:
        model, checkpoint = utils.load_checkpoint(config.CHECKPOINT_DIR / f"{name}.pt")
        normalized = utils.normalize(windows, checkpoint["mean"], checkpoint["std"])
        probs = utils.predict(model, normalized, "cpu")
        predictions[name] = probs.argmax(axis=1)
        confidence[name] = probs.max(axis=1)

    output.mkdir(parents=True, exist_ok=True)
    with (output / "subjects.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject", "windows", *predictions])
        for subject in np.unique(subjects):
            mask = subjects == subject
            scores = [(pred[mask] == labels[mask]).mean() for pred in predictions.values()]
            writer.writerow([subject, mask.sum(), *scores])

    with (output / "errors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        columns = [col for name in predictions for col in (name, f"{name}_confidence")]
        writer.writerow(["window", "subject", "activity", *columns])
        for i in np.flatnonzero(np.any(np.stack(list(predictions.values())) != labels, axis=0)):
            row = [i, subjects[i], config.CLASSES[labels[i]]]
            for name, pred in predictions.items():
                row.extend([config.CLASSES[pred[i]], confidence[name][i]])
            writer.writerow(row)

    report = [f"# Checkpoint comparison ({split} split)", "",
              f"{len(labels)} windows from {len(np.unique(subjects))} subjects.", "",
              "| Model | Correct | Accuracy | Most frequent error (count) |",
              "|---|---:|---:|---|"]
    for name, pred in predictions.items():
        wrong = pred != labels
        counts = np.zeros((config.N_CLASSES, config.N_CLASSES), dtype=int)
        np.add.at(counts, (labels[wrong], pred[wrong]), 1)
        error = "None"
        if wrong.any():
            actual, predicted = np.unravel_index(counts.argmax(), counts.shape)
            error = f"{config.CLASSES[actual]} → {config.CLASSES[predicted]} ({counts.max()})"
        report.append(f"| {name} | {(~wrong).sum()} | {(~wrong).mean():.2%} | {error} |")
    report.extend(["", "| Model A | Model B | Both correct | Only A correct | Only B correct | Both wrong |",
                   "|---|---|---:|---:|---:|---:|"])
    for a, b in combinations(predictions, 2):
        first = predictions[a] == labels
        second = predictions[b] == labels
        report.append(f"| {a} | {b} | {(first & second).sum()} | {(first & ~second).sum()} "
                      f"| {(~first & second).sum()} | {(~first & ~second).sum()} |")
    summary = "\n".join(report) + "\n"
    (output / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("demo", "test"), default="demo")
    parser.add_argument("--output", type=Path, help="override the output directory")
    args = parser.parse_args()
    compare(args.split, args.output or config.RESULTS_DIR / "comparison" / args.split)
