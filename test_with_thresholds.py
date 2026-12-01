import json, glob, numpy as np
from sklearn import metrics as ms

C = ["CD", "HYP", "MI", "NORM", "STTC"]
y = np.load("y_test_multilabel.npy")
p = np.mean([np.load(f) for f in sorted(glob.glob("probs_multilabel_prior_seed*.npy"))], axis=0)
t = np.array([json.load(open("thresholds_multilabel_prior.json"))["thresholds"][c] for c in C])

for name, pred in [("0.5 everywhere", (p >= 0.5).astype(int)),
                   ("tuned on fold 9", (p >= t).astype(int))]:
    print(f"\n=== thresholds: {name} ===")
    print(ms.classification_report(y, pred, target_names=C, zero_division=0, digits=3))