"""Pick one decision threshold PER CLASS on the validation fold, then freeze them.

Why this exists: your model's HYP recall is 0.41-0.48 while its HYP AUC is 0.914.
That gap is not a model problem, it is a threshold problem - a single 0.5 cut is
wrong for a rare class. Thresholds are chosen on fold 9 ONLY and never on fold 10,
so this does not leak into your reported test results.

Usage (PowerShell):
    $env:TASK="multilabel"; $env:GRAPH_MODE="prior"; python tune_thresholds.py

Writes: thresholds_<task>_<mode>.json
"""
import os, glob, json

os.environ.setdefault("TASK", "multilabel")
os.environ.setdefault("GRAPH_MODE", "gat")
os.environ["QUICK"] = "0"

import numpy as np
import torch
from sklearn import metrics as ms

import ptbxl_train as P          # model classes + data loaders, no training runs on import

TASK = P.TASK
MODE = P.GRAPH_MODE
CLASSES = P.CLASSES

PRIOR = np.array([
    [0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0], [1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0],
    [1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0], [0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1],
    [0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0], [0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0],
    [0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1], [0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0],
    [0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1], [1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0]],
    dtype=np.float32)


def build_adj(graph_mode):
    """Rebuild the adjacency a checkpoint was trained with."""
    if graph_mode == "identity":
        return np.eye(12, dtype=np.float32)
    if graph_mode == "prior":
        a = PRIOR.copy()
    else:                                     # "gat" and "none"
        a = np.ones((12, 12), np.float32)
    np.fill_diagonal(a, 1.0)
    return a


def load_models(task, mode):
    """Every saved seed for this task+mode. Returns (models, mu, sd)."""
    files = sorted(glob.glob(f"model_{task}_{mode}_seed*.pth"))
    if not files:
        raise SystemExit(f"No model_{task}_{mode}_seed*.pth found. Train first.")
    models, mu, sd = [], None, None
    adj = torch.from_numpy(build_adj(mode))
    for f in files:
        ck = torch.load(f, map_location="cpu", weights_only=False)
        m = P.ECGGraphNet(len(CLASSES), adj, ck["graph_mode"] != "none", ck["d"])
        m.load_state_dict(ck["state_dict"])
        m.to(P.device).eval()
        models.append(m)
        if mu is None:                        # identical across seeds: train-fold statistics
            mu, sd = ck["mu"], ck["sd"]
    print(f"Loaded {len(files)} model(s): {', '.join(files)}")
    return models, mu, sd


@torch.no_grad()
def ensemble_proba(models, X, bs=128):
    """Mean probability over the loaded seeds. X: float32 (N, 12, 1000), normalised."""
    Xt = torch.from_numpy(X)
    total = None
    for m in models:
        out = []
        for i in range(0, len(Xt), bs):
            with torch.autocast(device_type=P.device.type, dtype=torch.float16, enabled=P.use_amp):
                lo = m(Xt[i:i + bs].to(P.device)).float()
            out.append((torch.sigmoid(lo) if TASK == "multilabel"
                        else torch.softmax(lo, 1)).cpu())
        p = torch.cat(out).numpy()
        total = p if total is None else total + p
    return total / len(models)


if __name__ == "__main__":
    if TASK != "multilabel":
        raise SystemExit("Per-class thresholds only apply to TASK=multilabel "
                         "(the single-label task uses argmax).")

    models, mu, sd = load_models(TASK, MODE)

    root = P.find_root()
    df = P.load_meta(root)
    X, ok = P.load_signals(root, df)
    df, X = df[ok], X[ok]
    X = (X - mu) / sd                                   # SAME statistics as training

    va = df.strat_fold.values == 9                      # validation fold, never fold 10
    Xva, yva = X[va], P.make_labels(df)[va]
    print(f"Validation records: {va.sum()}")

    pva = ensemble_proba(models, Xva)

    grid = np.arange(0.05, 0.96, 0.01)
    thresholds, rows = {}, []
    for c, name in enumerate(CLASSES):
        f1s = [ms.f1_score(yva[:, c], (pva[:, c] >= t).astype(int), zero_division=0) for t in grid]
        best = int(np.argmax(f1s))
        thresholds[name] = round(float(grid[best]), 2)
        at_half = ms.f1_score(yva[:, c], (pva[:, c] >= 0.5).astype(int), zero_division=0)
        rows.append((name, grid[best], at_half, f1s[best]))

    print(f"\n{'class':<6}{'threshold':>11}{'F1 @0.5':>10}{'F1 @tuned':>12}")
    for name, t, f_half, f_best in rows:
        print(f"{name:<6}{t:>11.2f}{f_half:>10.3f}{f_best:>12.3f}")

    macro_half = np.mean([r[2] for r in rows])
    macro_best = np.mean([r[3] for r in rows])
    print(f"{'macro':<6}{'':>11}{macro_half:>10.3f}{macro_best:>12.3f}   (validation fold)")

    out = f"thresholds_{TASK}_{MODE}.json"
    with open(out, "w") as fh:
        json.dump({"task": TASK, "graph_mode": MODE, "classes": CLASSES,
                   "thresholds": thresholds, "n_models": len(models)}, fh, indent=2)
    print(f"\nSaved {out}")
    print("These were chosen on fold 9 only. Report test numbers with them frozen.")