import os, glob
import numpy as np
from sklearn import metrics as ms

TASK = os.environ.get("TASK", "multilabel")
CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]
N_BOOT = 5000
rng = np.random.default_rng(0)

y = np.load(f"y_test_{TASK}.npy")
runs = {}
for mode in ("gat", "identity", "none", "prior"):
    files = sorted(glob.glob(f"probs_{TASK}_{mode}_seed*.npy"))
    if files:
        runs[mode] = [np.load(f) for f in files]
        print(f"{mode:<9}: {len(files)} runs")
if not runs:
    raise SystemExit(f"No probs_{TASK}_*.npy files found. Run ptbxl_train.py first (QUICK must be off).")


def macro_auc(yy, p):
    if TASK == "multilabel":
        return ms.roc_auc_score(yy, p, average="macro")
    return ms.roc_auc_score(yy, p, multi_class="ovr", average="macro")


def class_auc(yy, p, c):
    t = yy[:, c] if TASK == "multilabel" else (yy == c).astype(int)
    return ms.roc_auc_score(t, p[:, c])


def macro_f1(yy, p):
    pred = (p >= 0.5).astype(int) if TASK == "multilabel" else p.argmax(1)
    return ms.f1_score(yy, pred, average="macro", zero_division=0)


def accuracy(yy, p):
    return ms.accuracy_score(yy, p.argmax(1))


def boot_indices():
    while True:
        i = rng.integers(0, len(y), len(y))
        yy = y[i]
        if TASK == "multilabel":
            if ((yy.sum(0) > 0) & (yy.sum(0) < len(yy))).all():
                return i
        elif len(np.unique(yy)) == len(CLASSES):
            return i


print(f"\n=== Per-seed results, task={TASK} (mean +/- sample std over seeds) ===")
for mode, P in runs.items():
    a = np.array([macro_auc(y, p) for p in P])
    f = np.array([macro_f1(y, p) for p in P]) * 100
    sd = lambda v: v.std(ddof=1) if len(v) > 1 else 0.0
    line = f"{mode:<9} AUC {a.mean():.4f} +/- {sd(a):.4f}   macroF1 {f.mean():.1f} +/- {sd(f):.1f}"
    if TASK == "single":
        acc = np.array([accuracy(y, p) for p in P]) * 100
        line += f"   Acc {acc.mean():.1f} +/- {sd(acc):.1f}"
    print(line)

print("\n=== Seed-ensemble, with 95% bootstrap CI over test records ===")
ens = {m: np.mean(P, axis=0) for m, P in runs.items()}
idx = [boot_indices() for _ in range(N_BOOT)]
for mode, p in ens.items():
    b = [macro_auc(y[i], p[i]) for i in idx]
    lo, hi = np.percentile(b, [2.5, 97.5])
    print(f"{mode:<9} macro AUC {macro_auc(y, p):.4f}  [{lo:.4f}, {hi:.4f}]")
    for c, name in enumerate(CLASSES):
        b = [class_auc(y[i], p[i], c) for i in idx]
        lo, hi = np.percentile(b, [2.5, 97.5])
        print(f"    AUC {name:<5} {class_auc(y, p, c):.4f}  [{lo:.4f}, {hi:.4f}]")

print("\n=== Paired comparison: does message passing between leads help? ===")
pairs = [("gat", "identity"), ("gat", "none"), ("identity", "none"), ("prior", "gat"), ("prior", "identity")]
metrics = [("macro AUC", macro_auc), ("macro F1", macro_f1)]
if TASK == "single":
    metrics.append(("accuracy", accuracy))
for a, b in pairs:
    if a not in runs or b not in runs:
        continue
    for name, fn in metrics:
        d = [np.mean([fn(y[i], p[i]) for p in runs[a]]) - np.mean([fn(y[i], p[i]) for p in runs[b]])
             for i in idx]
        lo, hi = np.percentile(d, [2.5, 97.5])
        verdict = "includes 0 -> not established" if lo <= 0 <= hi else "excludes 0"
        print(f"{a} minus {b:<9} {name:<10} mean {np.mean(d):+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  ({verdict})")