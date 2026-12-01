"""Run the trained model on ONE ECG recording and print what it finds.

This is the end point: a 12-lead ECG goes in, five probabilities come out.

Usage (PowerShell), with the venv active and run from E:\\cardio\\CVDLLM:

    # a PTB-XL record by its id
    $env:TASK="multilabel"; $env:GRAPH_MODE="prior"; python predict.py --ecg_id 21837

    # any WFDB recording, given WITHOUT the .hea/.dat extension
    python predict.py --record data/records100/21000/21837_lr

    # a plain CSV: 12 columns (leads) x N rows (samples), no header
    python predict.py --csv my_ecg.csv --fs 500

Expects the lead order PTB-XL uses:
    I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6

NOT A MEDICAL DEVICE. These are model outputs on a research dataset, not a
diagnosis, and the model has only ever been tested on PTB-XL.
"""
import os, sys, json, argparse

os.environ.setdefault("TASK", "multilabel")
os.environ.setdefault("GRAPH_MODE", "gat")
os.environ["QUICK"] = "0"

import numpy as np
import torch

import ptbxl_train as P
from tune_thresholds import load_models, ensemble_proba, build_adj   # shared, keeps the two in step

CLASSES = P.CLASSES
TASK, MODE = P.TASK, P.GRAPH_MODE
TARGET_FS, TARGET_LEN = 100, 1000          # the model was trained on 10 s at 100 Hz

FULL_NAME = {
    "CD":   "Conduction disturbance",
    "HYP":  "Hypertrophy",
    "MI":   "Myocardial infarction",
    "NORM": "Normal ECG",
    "STTC": "ST/T change",
}


def to_model_shape(sig, fs):
    """(samples, leads) at any rate -> (12, 1000) at 100 Hz."""
    x = np.nan_to_num(np.asarray(sig, dtype=np.float32))
    if x.ndim != 2:
        sys.exit(f"Expected a 2-D signal, got shape {x.shape}")
    if x.shape[0] < x.shape[1]:              # already (leads, samples)
        x = x.T
    if x.shape[1] != 12:
        sys.exit(f"Expected 12 leads, found {x.shape[1]}. "
                 "This model needs a full 12-lead recording.")
    x = x.T                                  # (12, samples)

    if fs != TARGET_FS:
        from scipy.signal import resample
        n = int(round(x.shape[1] * TARGET_FS / fs))
        x = resample(x, n, axis=1).astype(np.float32)
        print(f"Resampled {fs} Hz -> {TARGET_FS} Hz ({n} samples)")

    if x.shape[1] > TARGET_LEN:              # take the first 10 seconds
        print(f"Trimming {x.shape[1]} samples to the first {TARGET_LEN} (10 s)")
        x = x[:, :TARGET_LEN]
    elif x.shape[1] < TARGET_LEN:
        print(f"Padding {x.shape[1]} samples up to {TARGET_LEN} - a short recording "
              "is outside what the model saw in training, treat the output with care")
        x = np.pad(x, ((0, 0), (0, TARGET_LEN - x.shape[1])))
    return x


def read_input(args):
    if args.csv:
        arr = np.loadtxt(args.csv, delimiter=",")
        return to_model_shape(arr, args.fs or TARGET_FS), args.csv

    import wfdb
    if args.ecg_id is not None:
        root = P.find_root()
        import pandas as pd
        meta = pd.read_csv(os.path.join(root, "ptbxl_database.csv"), index_col="ecg_id")
        if args.ecg_id not in meta.index:
            sys.exit(f"ecg_id {args.ecg_id} is not in ptbxl_database.csv")
        path = os.path.join(root, meta.loc[args.ecg_id, "filename_lr"])
        label = f"PTB-XL ecg_id {args.ecg_id}"
    else:
        path = args.record
        label = path

    sig, fields = wfdb.rdsamp(path)
    return to_model_shape(sig, args.fs or fields["fs"]), label


def main():
    ap = argparse.ArgumentParser(description="Classify one 12-lead ECG.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--record", help="WFDB path without the .hea/.dat extension")
    src.add_argument("--ecg_id", type=int, help="a PTB-XL ecg_id")
    src.add_argument("--csv", help="CSV of 12 lead columns, no header")
    ap.add_argument("--fs", type=float, default=None, help="sampling rate; needed for --csv")
    args = ap.parse_args()

    x, label = read_input(args)

    models, mu, sd = load_models(TASK, MODE)
    x = ((x[None, ...] - mu) / sd).astype(np.float32)      # training statistics, not this record's
    probs = ensemble_proba(models, x)[0]

    tfile = f"thresholds_{TASK}_{MODE}.json"
    if os.path.exists(tfile):
        thr = json.load(open(tfile))["thresholds"]
        thr_note = f"tuned on the validation fold ({tfile})"
    else:
        thr = {c: 0.5 for c in CLASSES}
        thr_note = "default 0.5 - run tune_thresholds.py for better recall on HYP"

    order = np.argsort(-probs)
    print("\n" + "=" * 62)
    print(f"ECG: {label}")
    print(f"Model: {MODE}, {len(models)} seed(s) averaged | thresholds: {thr_note}")
    print("=" * 62)
    print(f"{'finding':<26}{'probability':>13}{'threshold':>11}{'flag':>8}")
    for c in order:
        name = CLASSES[c]
        hit = probs[c] >= thr[name]
        print(f"{FULL_NAME[name]+' ('+name+')':<26}{probs[c]:>13.3f}"
              f"{thr[name]:>11.2f}{('YES' if hit else '-'):>8}")

    flagged = [CLASSES[c] for c in order if probs[c] >= thr[CLASSES[c]]]
    print("-" * 62)
    print("Flagged:", ", ".join(flagged) if flagged else "nothing above threshold")
    print("\nResearch output on a model trained and tested only on PTB-XL.")
    print("Not a diagnosis and not validated for clinical use.")


if __name__ == "__main__":
    main()