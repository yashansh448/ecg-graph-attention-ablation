# Does inter-lead message passing help 12-lead ECG classification?

A capacity-matched ablation of graph attention over ECG leads, on PTB-XL.

**Short answer: no.** Across 30 training runs and four graph topologies, letting the 12 ECG
leads exchange information gives no measurable benefit over an identical model in which each
lead attends only to itself — at a performance level matching published PTB-XL benchmarks.

---

## The finding

| Variant | Adjacency | Macro AUC (5 seeds) | Ensemble AUC |
|---|---|---|---|
| `prior` | anatomical — neighbouring leads only | 0.9330 ± 0.0005 | **0.9367** |
| `gat` | all-to-all | 0.9319 ± 0.0008 | 0.9356 |
| `identity` | **self-only — the control** | 0.9319 ± 0.0010 | 0.9351 |
| `none` | graph layers removed | 0.9315 ± 0.0012 | 0.9354 |

Paired bootstrap over test records, 5,000 resamples, seeds averaged inside each resample:

| Comparison | Macro AUC | 95% CI | Verdict |
|---|---|---|---|
| `gat` − `identity` | +0.0000 | [−0.0014, +0.0014] | not established |
| `prior` − `identity` | +0.0011 | [−0.0003, +0.0025] | not established |
| `prior` − `gat` | +0.0011 | [−0.0000, +0.0022] | not established |
| `gat` − `none` (macro F1) | +0.0063 | [+0.0004, +0.0121] | **excludes 0** |
| `identity` − `none` (macro F1) | +0.0078 | [+0.0020, +0.0136] | **excludes 0** |

Not one macro-AUC comparison establishes a difference. The only intervals that clear zero are
against `none` — and the self-only control captures that gain *more fully* than either graph
does. The benefit comes from the two extra layers, not from what passes through them.

## Performance, for context

The null result only matters if the model is any good. It is.

| Model | Accuracy | Notes |
|---|---|---|
| **This model** | **80.8%** | 0.9367 macro AUC |
| ResNet-1D | 78.2% | strongest baseline, matched training recipe |
| CNN | 77.3% | matched recipe |
| BiLSTM | 72.7% | matched recipe |
| Random forest | 61.4% | summary-statistic features |
| Majority class | 55.3% | always predict NORM |

The reference [PTB-XL benchmark](https://github.com/helme/ecg_ptbxl_benchmarking) reports 0.930
macro AUC for `resnet1d_wang` under the same fold protocol.

## A second result: thresholds beat architecture

Selecting one decision threshold per class on the validation fold — zero parameters, zero
training — outperforms every architectural change tested:

| Test-fold metric | 0.5 everywhere | Tuned on fold 9 |
|---|---|---|
| Macro F1 | 0.748 | **0.768** |
| Macro recall | 0.706 | **0.815** |
| Macro precision | 0.821 | 0.727 |
| HYP recall | 0.426 | **0.715** |

Reported with its costs: precision falls by almost as much as recall rises, and implausible
NORM-plus-abnormal co-flagging rises from the ground-truth rate of 2.4% to 8.0%.

---

## Setup

Requires Python 3.9+ and a CUDA GPU (trained on an RTX 3050, 4 GB).

```bash
git clone https://github.com/YOUR_USERNAME/ecg-graph-attention-ablation.git
cd ecg-graph-attention-ablation
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
```

Install PyTorch separately to match your CUDA version — see
[pytorch.org/get-started](https://pytorch.org/get-started/locally/).

### Data

PTB-XL is not included (about 2 GB). Download it from PhysioNet:

```
https://physionet.org/content/ptb-xl/1.0.3/
```

Unpack it anywhere under `./data/`. The scripts search recursively for
`ptbxl_database.csv`, so the exact folder layout does not matter.

---

## Reproducing the results

**Without a GPU.** The saved test probabilities are in this repo, so every table above can be
regenerated in seconds:

```bash
TASK=multilabel python evaluate_runs.py
python test_with_thresholds.py
```

**With a GPU.** Full retraining is 30 runs at roughly 20 minutes each:

```bash
# the four topologies, 5 seeds each
export QUICK=0 TASK=multilabel
for mode in gat identity none prior; do
  for seed in 1 2 3 4 5; do
    GRAPH_MODE=$mode SEED=$seed python ptbxl_train.py
  done
done

# then
python evaluate_runs.py
python tune_thresholds.py
```

On Windows PowerShell:

```powershell
$env:QUICK="0"; $env:TASK="multilabel"
foreach ($mode in "gat","identity","none","prior") {
  $env:GRAPH_MODE=$mode
  1..5 | % { $env:SEED=$_; python ptbxl_train.py }
}
```

### Classify a single ECG

```bash
python predict.py --ecg_id 9                      # a PTB-XL record
python predict.py --record path/to/recordname     # any WFDB recording
python predict.py --csv my_ecg.csv --fs 500       # 12 columns, no header
```

Or run the web interface and upload a file at `http://127.0.0.1:5000`:

```bash
TASK=multilabel GRAPH_MODE=prior python app.py
```

---

## Layout

| File | Purpose |
|---|---|
| `ptbxl_train.py` | Training and evaluation for one run. Task, topology and seed from environment variables |
| `evaluate_runs.py` | Seed aggregation, bootstrap CIs, all paired comparisons |
| `tune_thresholds.py` | Per-class thresholds selected on the validation fold |
| `test_with_thresholds.py` | Applies the frozen thresholds to the test fold |
| `baselines.py` | Five classical models on summary-statistic features |
| `baselines_nn.py` | CNN, BiLSTM and ResNet-1D, with a `MATCHED` flag for the shared training recipe |
| `predict.py` | Single-recording inference from the command line |
| `app.py` | Flask upload interface with a 12-lead plot |
| `probs_*.npy` | Saved test probabilities, one file per run |
| `thresholds_*.json` | The frozen per-class thresholds |

Model checkpoints (`*.pth`) are not committed. Retrain, or request them.

---

## Method notes

- **Official patient-wise split.** PTB-XL's `strat_fold`: 1–8 train, 9 validation, 10 test.
  No patient appears in more than one split. The test fold is 2,163 records, which matches
  independent implementations of the same protocol.
- **The control.** `identity` keeps both GAT layers, all four heads, the LayerNorms and all
  656,369 parameters. Only the adjacency becomes the identity matrix. This separates message
  passing from model capacity — which the usual "delete the layers" ablation does not.
- **Five seeds per arm**, with standard deviations reported. Seed spread exceeds some of the
  differences being compared.
- **Bootstrap over test records**, 5,000 resamples, averaging across seeds inside each resample.
- **Thresholds frozen** on fold 9 before fold 10 was evaluated.

### A withdrawn result

At 500 bootstrap resamples, `prior` − `gat` on macro AUC read [+0.0001, +0.0023], excluding
zero. At 5,000 resamples the same comparison reads [−0.0000, +0.0022]. The 2.5th percentile
estimated from 500 draws carried Monte Carlo error larger than the 0.0001 margin. The result
was withdrawn rather than reported. With ten paired comparisons, one would be expected to
exclude zero by chance under a true null in any case.

---

## Limitations

- **One dataset.** Everything here is PTB-XL. The claim is scoped to it.
- **One encoder.** A weaker per-lead encoder might leave the graph something useful to do;
  untested.
- **Two graph constructions.** All-to-all and an anatomical prior. A learned adjacency was not
  tested.
- **Not a reproduction of CVDLLM.** This project takes one idea — graph attention across leads —
  and tests it. The original paper's HRV branch, text-embedding branch and CNN+BiLSTM encoder are
  not implemented here.
- **No clinical validation.** A research artefact. Not a diagnostic tool, and not assessed by a
  clinician.

---

## Data and attribution

ECG data from **PTB-XL**, used under its PhysioNet licence:

> Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., Schaeffter, T. (2020).
> *PTB-XL, a large publicly available electrocardiography dataset.* PhysioNet.

Benchmark comparison figures from the
[PTB-XL benchmarking repository](https://github.com/helme/ecg_ptbxl_benchmarking)
(Strodthoff et al., *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL*).

The graph attention idea tested here comes from Qiu, Wang, Tan and Jin, *CVDLLM: Automated
Cardiovascular Disease Diagnosis With Large-Language-Model-Assisted Graph Attentive Feature
Interaction*, IEEE TAI, 2025. **This repository makes no claim about that paper's reported
results**, whose implementation was not run on this split.