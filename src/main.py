"""Entry point: train / evaluate HAR models on UCI HAR.

Usage (run from the repository root):
    python src/main.py all                      # everything: baselines, 3 nets, random-split check
    python src/main.py train --model cnn        # one network (mlp | cnn | gru)
    python src/main.py baseline                 # SVM + logistic regression on 561 features
    python src/main.py random-split --model cnn # same net on a random (subject-mixed) split
    python src/main.py evaluate --checkpoint checkpoints/cnn.pt
"""
import argparse
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config
import utils
from model import build_model, count_params


# ------------------------------------------------------------- splits
def subject_split(data):
    """Official subject-wise split; 3 training subjects become validation."""
    val = np.isin(data["s_train"], config.VAL_SUBJECTS)
    return (data["X_train"][~val], data["y_train"][~val],
            data["X_train"][val], data["y_train"][val],
            data["X_test"], data["y_test"])


def random_split(data):
    """Pool all windows and split at random (same sizes as the subject split).
    Windows from the same person then land in both train and test."""
    X = np.concatenate([data["X_train"], data["X_test"]])
    y = np.concatenate([data["y_train"], data["y_test"]])
    n_test = len(data["y_test"])
    n_val = int(np.isin(data["s_train"], config.VAL_SUBJECTS).sum())
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=n_test, stratify=y,
                                              random_state=config.SEED)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=n_val, stratify=y_tr,
                                              random_state=config.SEED)
    return X_tr, y_tr, X_va, y_va, X_te, y_te


# ----------------------------------------------------------- training
def train_network(name, X_tr, y_tr, X_va, y_va, device, verbose=True):
    """Train with AdamW, halving the LR when val macro-F1 plateaus; keep the
    weights with the best val macro-F1."""
    utils.set_seed()
    model = build_model(name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=config.LR_FACTOR, patience=config.LR_PATIENCE)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    loader = utils.make_loader(X_tr, y_tr, shuffle=True)

    best_f1, best_state, best_epoch, bad = -1.0, None, 0, 0
    history = []
    for epoch in range(1, config.MAX_EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
        val = utils.compute_metrics(y_va, utils.predict(model, X_va, device).argmax(1))
        lr = opt.param_groups[0]["lr"]          # LR used for this epoch
        sched.step(val["macro_f1"])
        history.append({"epoch": epoch, "lr": lr, "train_loss": total / len(y_tr),
                        "val_acc": val["accuracy"], "val_f1": val["macro_f1"]})
        if verbose:
            print(f"  [{name}] epoch {epoch:2d}  lr {lr:.1e}  loss {total / len(y_tr):.4f}  "
                  f"val acc {val['accuracy']:.4f}  val F1 {val['macro_f1']:.4f}")
        if val["macro_f1"] > best_f1:
            best_f1, best_state, best_epoch, bad = val["macro_f1"], copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= config.PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "best_val_f1": best_f1, "history": history}


def run_network(name, data, device, split="subject", save=True):
    """Normalize, train, evaluate on test, save checkpoint + results."""
    X_tr, y_tr, X_va, y_va, X_te, y_te = (subject_split if split == "subject" else random_split)(data)
    mean, std = utils.channel_stats(X_tr)
    X_tr, X_va, X_te = (utils.normalize(a, mean, std) for a in (X_tr, X_va, X_te))

    t0 = time.time()
    model, info = train_network(name, X_tr, y_tr, X_va, y_va, device)
    secs = time.time() - t0
    m = utils.compute_metrics(y_te, utils.predict(model, X_te, device).argmax(1))
    m.update(params=count_params(model), train_seconds=round(secs, 1), split=split, **info)
    tag = name if split == "subject" else f"{name}_random_split"
    print(f"[{tag}] test acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}  "
          f"({m['params']:,} params, {secs:.0f}s, best epoch {info['best_epoch']})")

    utils.save_json(m, config.RESULTS_DIR / f"metrics_{tag}.json")
    utils.plot_confusion(m["confusion_matrix"], f"{tag}: acc {m['accuracy']:.3f}",
                         config.RESULTS_DIR / f"confusion_{tag}.png")
    if save and split == "subject":
        utils.save_checkpoint(config.CHECKPOINT_DIR / f"{name}.pt", name, model, mean, std,
                              {k: m[k] for k in ("accuracy", "macro_f1")})
    return m


def run_baselines(data):
    """Classical ML on the 561 provided features, same subject-wise split.

    Like the networks, each baseline is trained on the 18 non-validation
    training subjects only; the 3 validation subjects are used just to pick C
    (by val macro-F1, the same criterion as early stopping for the networks)."""
    val = np.isin(data["s_train"], config.VAL_SUBJECTS)
    F, y = data["F_train"], data["y_train"]
    F_tr, y_tr, F_va, y_va = F[~val], y[~val], F[val], y[val]
    candidates = {
        "svm": (config.SVM_C_GRID, lambda C: SVC(C=C, kernel="rbf", gamma="scale")),
        "logreg": (config.LR_C_GRID, lambda C: LogisticRegression(C=C, max_iter=3000)),
    }
    results = {}
    for name, (grid, make_clf) in candidates.items():
        best = None                                  # (val macro-F1, C, fitted pipeline)
        val_f1 = {}
        for C in grid:
            pipe = make_pipeline(StandardScaler(), make_clf(C)).fit(F_tr, y_tr)
            val_f1[C] = utils.compute_metrics(y_va, pipe.predict(F_va))["macro_f1"]
            if best is None or val_f1[C] > best[0]:
                best = (val_f1[C], C, pipe)
        _, best_c, pipe = best
        m = utils.compute_metrics(data["y_test"], pipe.predict(data["F_test"]))
        m.update(C=best_c, best_val_f1=val_f1[best_c],
                 val_f1_by_C={str(c): f for c, f in val_f1.items()})
        print(f"[{name}] C={best_c:g} (val F1 {val_f1[best_c]:.4f})  "
              f"test acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}")
        utils.save_json(m, config.RESULTS_DIR / f"metrics_{name}.json")
        utils.plot_confusion(m["confusion_matrix"], f"{name}: acc {m['accuracy']:.3f}",
                             config.RESULTS_DIR / f"confusion_{name}.png")
        results[name] = m
    return results


def write_summary(results):
    rows = ["| Model | Input | Split | Params | Test acc | Macro-F1 |",
            "|---|---|---|---|---|---|"]
    for tag, m in results.items():
        inp = "561 features" if tag in ("svm", "logreg") else "raw 128x9"
        params = f"{m['params']:,}" if "params" in m else "-"
        rows.append(f"| {tag} | {inp} | {m.get('split', 'subject')} | {params} | "
                    f"{m['accuracy']:.4f} | {m['macro_f1']:.4f} |")
    text = "\n".join(rows) + "\n"
    (config.RESULTS_DIR / "summary.md").write_text(text)
    utils.save_json({k: {kk: v[kk] for kk in ("accuracy", "macro_f1")} for k, v in results.items()},
                    config.RESULTS_DIR / "summary.json")
    print("\n" + text)


def evaluate(path, data, device):
    model, ckpt = utils.load_checkpoint(path, device)
    X = utils.normalize(data["X_test"], ckpt["mean"], ckpt["std"])
    m = utils.compute_metrics(data["y_test"], utils.predict(model, X, device).argmax(1))
    print(f"{path}: test acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}")
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["all", "train", "baseline", "random-split", "evaluate"])
    p.add_argument("--model", choices=list(config.MODELS), default="cnn")
    p.add_argument("--checkpoint", default=str(config.CHECKPOINT_DIR / "cnn.pt"))
    a = p.parse_args()

    utils.set_seed()
    device = utils.get_device()
    print(f"device: {device}")
    data = utils.load_all()

    if a.command == "train":
        run_network(a.model, data, device)
    elif a.command == "baseline":
        run_baselines(data)
    elif a.command == "random-split":
        run_network(a.model, data, device, split="random", save=False)
    elif a.command == "evaluate":
        from pathlib import Path
        evaluate(Path(a.checkpoint), data, device)
    else:
        results = run_baselines(data)
        for name in config.MODELS:
            results[name] = run_network(name, data, device)
        results["cnn_random_split"] = run_network("cnn", data, device, split="random", save=False)
        write_summary(results)


if __name__ == "__main__":
    main()
