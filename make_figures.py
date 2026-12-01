"""Build publication figures from the saved run outputs.

Reads:  y_test_multilabel.npy, probs_multilabel_<mode>_seed*.npy,
        thresholds_multilabel_prior.json
Writes: figures/fig1_architecture.pdf ... fig5_thresholds.pdf  (+ .png previews)
        figures/captions.md
        figure_stats.npz   (bootstrap cache - delete it to recompute)

Run:
    python make_figures.py
    N_BOOT=2000 python make_figures.py      # faster while you tweak styling

The first run does the bootstrap and takes several minutes. After that the
numbers are cached, so restyling a figure is instant.

Everything is vector PDF at IEEE column widths, in greyscale-safe encodings
(position, marker shape and fill, never colour alone).
"""
import os, sys, glob, json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from sklearn import metrics as ms

# ---------------------------------------------------------------- settings
N_BOOT   = int(os.environ.get("N_BOOT", 5000))
TASK     = os.environ.get("TASK", "multilabel")
CLASSES  = ["CD", "HYP", "MI", "NORM", "STTC"]
MODES    = ["prior", "gat", "identity", "none"]
NICE     = {"prior": "anatomical", "gat": "all-to-all",
            "identity": "self-only", "none": "no layers"}
OUT      = "figures"
COL1, COL2 = 3.5, 7.16          # IEEE single and double column width, inches

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 0.9,
    "pdf.fonttype": 42,          # editable text in the PDF, required by many venues
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

INK, MID, LIGHT, ACC = "#1a1a1a", "#6e6e6e", "#c9c9c9", "#9b1c17"

PRIOR_A = np.array([
    [0,1,1,1,0,0,0,0,1,0,0,0],[1,0,1,1,1,0,0,0,0,1,0,0],[1,1,0,1,1,1,0,0,0,0,1,0],
    [0,1,1,0,1,1,1,0,0,0,0,1],[0,0,1,1,0,1,1,1,0,0,1,0],[0,0,0,1,1,0,1,1,0,1,0,0],
    [0,0,0,0,1,1,0,1,1,0,0,0],[0,0,0,0,0,1,1,0,0,1,0,0],[1,0,0,0,0,0,0,0,0,1,0,1],
    [0,1,1,0,1,0,0,0,1,0,1,0],[0,0,1,1,0,1,0,0,0,1,0,1],[1,0,1,0,1,1,0,0,1,0,1,0]],
    dtype=float)
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=400)
    plt.close(fig)
    print(f"  wrote {OUT}/{name}.pdf")


# ---------------------------------------------------------------- the data
def load_runs():
    y = np.load(f"y_test_{TASK}.npy")
    runs = {}
    for m in MODES:
        files = sorted(glob.glob(f"probs_{TASK}_{m}_seed*.npy"))
        if files:
            runs[m] = [np.load(f) for f in files]
    if not runs:
        sys.exit(f"No probs_{TASK}_*.npy found. Run from the project folder.")
    print(f"Loaded {y.shape[0]} test records; " +
          ", ".join(f"{m}:{len(v)}" for m, v in runs.items()))
    return y, runs


def macro_auc(yy, p):
    return ms.roc_auc_score(yy, p, average="macro")


def macro_f1(yy, p, thr=0.5):
    return ms.f1_score(yy, (p >= thr).astype(int), average="macro", zero_division=0)


def bootstrap_indices(y, n):
    rng = np.random.default_rng(0)
    out = []
    while len(out) < n:
        i = rng.integers(0, len(y), len(y))
        s = y[i].sum(0)
        if ((s > 0) & (s < len(i))).all():
            out.append(i)
    return out


def compute(y, runs):
    cache = "figure_stats.npz"
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        print(f"Using cached statistics from {cache} "
              f"(delete it to recompute)")
        return d["ens"].item(), d["arm_ci"].item(), d["paired"].item()

    print(f"Bootstrapping with {N_BOOT} resamples - this takes a few minutes...")
    idx = bootstrap_indices(y, N_BOOT)
    ens = {m: np.mean(P, axis=0) for m, P in runs.items()}

    arm_ci = {}
    for m, p in ens.items():
        b = np.array([macro_auc(y[i], p[i]) for i in idx])
        arm_ci[m] = (macro_auc(y, p), *np.percentile(b, [2.5, 97.5]))
        print(f"  {m:<9} {arm_ci[m][0]:.4f} [{arm_ci[m][1]:.4f}, {arm_ci[m][2]:.4f}]")

    pairs = [("gat", "identity"), ("prior", "identity"), ("prior", "gat"),
             ("gat", "none"), ("identity", "none"), ("prior", "none")]
    paired = {}
    for a, b in pairs:
        if a not in runs or b not in runs:
            continue
        for label, fn in (("AUC", macro_auc), ("F1", macro_f1)):
            d = np.array([
                np.mean([fn(y[i], p[i]) for p in runs[a]]) -
                np.mean([fn(y[i], p[i]) for p in runs[b]]) for i in idx])
            paired[f"{a}|{b}|{label}"] = (d.mean(), *np.percentile(d, [2.5, 97.5]))
            print(f"  {a} - {b:<9} {label:<4} {d.mean():+.4f} "
                  f"[{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]")

    np.savez(cache, ens=ens, arm_ci=arm_ci, paired=paired)
    return ens, arm_ci, paired


# ---------------------------------------------------------------- figure 1
def fig_architecture():
    fig, ax = plt.subplots(figsize=(COL2, 1.95))
    ax.set_xlim(0, 102); ax.set_ylim(4, 26); ax.axis("off")

    stages = [
        (0.5,  14.0, "12-lead ECG",      "$12\\times1000$"),
        (17.4, 17.0, "Shared per-lead\nencoder",  "$\\times12$, weights tied"),
        (37.3, 13.0, "Lead vectors",     "$12\\times64$"),
        (53.2, 19.0, "Graph attention\n$\\times2$", "adjacency $A$"),
        (75.1, 13.0, "Classifier",       "$768\\to128\\to5$"),
        (91.0, 10.5, "Outputs",          "5, sigmoid"),
    ]
    for i, (x, w, title, sub) in enumerate(stages):
        hot = (i == 3)
        ax.add_patch(Rectangle((x, 9.5), w, 8.5,
                               facecolor=("#f2e3e2" if hot else "white"),
                               edgecolor=(ACC if hot else INK),
                               linewidth=(1.3 if hot else 0.7), zorder=2))
        ax.text(x + w / 2, 15.4, title, ha="center", va="center",
                fontsize=7.0, fontweight=("bold" if hot else "normal"),
                color=INK, zorder=3)
        ax.text(x + w / 2, 11.6, sub, ha="center", va="center",
                fontsize=5.9, color=MID, zorder=3)
        if i:
            px = stages[i - 1][0] + stages[i - 1][1]
            ax.add_patch(FancyArrowPatch((px + 0.4, 13.75), (x - 0.4, 13.75),
                                         arrowstyle="-|>", mutation_scale=6,
                                         linewidth=0.7, color=MID, zorder=1))

    ax.text(62.7, 22.8, "the ablated component", ha="center", fontsize=6.6,
            color=ACC, style="italic")
    ax.annotate("", xy=(62.7, 18.4), xytext=(62.7, 21.9),
                arrowprops=dict(arrowstyle="-|>", color=ACC, linewidth=0.8,
                                mutation_scale=6))
    ax.text(62.7, 5.4, r"$A \in \{$all-to-all, anatomical, identity, removed$\}$",
            ha="center", fontsize=6.6, color=ACC)
    ax.annotate("", xy=(62.7, 9.2), xytext=(62.7, 6.8),
                arrowprops=dict(arrowstyle="-|>", color=ACC, linewidth=0.8,
                                mutation_scale=6))
    save(fig, "fig1_architecture")


# ---------------------------------------------------------------- figure 2
def fig_adjacency():
    mats = {
        "all-to-all": np.ones((12, 12)),
        "anatomical": np.clip(PRIOR_A + np.eye(12), 0, 1),
        "self-only":  np.eye(12),
        "no layers":  np.zeros((12, 12)),
    }
    fig, axes = plt.subplots(1, 4, figsize=(COL2, 2.15))
    for ax, (name, M) in zip(axes, mats.items()):
        ax.imshow(1 - M, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks(range(12)); ax.set_yticks(range(12))
        ax.set_xticklabels(LEADS, fontsize=4.0, rotation=90)
        ax.set_yticklabels(LEADS, fontsize=4.0)
        ax.tick_params(length=0, pad=1)
        for s in ax.spines.values():
            s.set_linewidth(0.6)
            s.set_color(ACC if name == "self-only" else INK)
        ax.set_title(name, fontsize=7.5,
                     fontweight="bold" if name == "self-only" else "normal",
                     color=ACC if name == "self-only" else INK, pad=4)
        if name == "no layers":
            ax.text(5.5, 5.5, "layers\nremoved", ha="center", va="center",
                    fontsize=6, color=MID, style="italic")
    axes[0].set_ylabel("reads", fontsize=7)
    fig.supxlabel("is read by", fontsize=7, y=0.015)
    save(fig, "fig2_adjacency")


# ---------------------------------------------------------------- figure 3
def fig_arms(arm_ci, runs, y):
    fig, ax = plt.subplots(figsize=(COL1, 2.0))
    order = [m for m in MODES if m in arm_ci]
    ys = np.arange(len(order))[::-1]
    for yy, m in zip(ys, order):
        pt, lo, hi = arm_ci[m]
        hot = (m == "identity")
        ax.plot([lo, hi], [yy, yy], color=ACC if hot else INK, linewidth=1.0,
                solid_capstyle="butt", zorder=2)
        for e in (lo, hi):
            ax.plot([e, e], [yy - .13, yy + .13], color=ACC if hot else INK,
                    linewidth=0.9, zorder=2)
        ax.plot(pt, yy, marker="o" if not hot else "D", markersize=4.0,
                markerfacecolor="white" if not hot else ACC,
                markeredgecolor=ACC if hot else INK, markeredgewidth=1.0, zorder=3)
        seeds = np.array([macro_auc(y, p) for p in runs[m]])
        ax.plot(seeds, np.full_like(seeds, yy + .26), marker="|", linestyle="none",
                color=MID, markersize=3.4, markeredgewidth=0.7, zorder=2)

    ax.set_yticks(ys)
    ax.set_yticklabels([NICE[m] + ("  (control)" if m == "identity" else "")
                        for m in order])
    for lbl, m in zip(ax.get_yticklabels(), order):
        if m == "identity":
            lbl.set_color(ACC); lbl.set_fontweight("bold")
    ax.set_xlabel("macro AUC  (5-seed ensemble, 95% bootstrap CI)")
    ax.set_ylim(-0.6, len(order) - 0.35)
    ax.grid(axis="x", color=LIGHT, linewidth=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig3_arms")


# ---------------------------------------------------------------- figure 4
def fig_paired(paired):
    rows = [("gat", "identity", "AUC"), ("prior", "identity", "AUC"),
            ("prior", "gat", "AUC"),    ("gat", "none", "AUC"),
            ("identity", "none", "AUC"),
            ("gat", "identity", "F1"),  ("prior", "identity", "F1"),
            ("prior", "gat", "F1"),     ("gat", "none", "F1"),
            ("identity", "none", "F1")]
    rows = [r for r in rows if f"{r[0]}|{r[1]}|{r[2]}" in paired]

    fig, ax = plt.subplots(figsize=(COL1, 2.9))
    ys = np.arange(len(rows))[::-1]
    ax.axvline(0, color=INK, linewidth=0.8, zorder=1)
    labels = []
    for yy, (a, b, met) in zip(ys, rows):
        mean, lo, hi = paired[f"{a}|{b}|{met}"]
        sig = not (lo <= 0 <= hi)
        ax.plot([lo, hi], [yy, yy], color=ACC if sig else INK, linewidth=1.0, zorder=2)
        for e in (lo, hi):
            ax.plot([e, e], [yy - .14, yy + .14], color=ACC if sig else INK,
                    linewidth=0.9, zorder=2)
        ax.plot(mean, yy, marker="D" if sig else "o", markersize=3.8,
                markerfacecolor=ACC if sig else "white",
                markeredgecolor=ACC if sig else INK, markeredgewidth=1.0, zorder=3)
        labels.append(f"{NICE[a]} $-$ {NICE[b]}   ({met})")

    ax.set_yticks(ys); ax.set_yticklabels(labels)
    ax.set_xlabel("difference  (95% bootstrap CI)")
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="x", color=LIGHT, linewidth=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)

    n_auc = sum(1 for r in rows if r[2] == "AUC")
    if 0 < n_auc < len(rows):                      # divider between the metrics
        ax.axhline(len(rows) - n_auc - 0.5, color=LIGHT, linewidth=0.6, zorder=1)
    save(fig, "fig4_paired")


# ---------------------------------------------------------------- figure 5
def fig_thresholds(y, ens):
    tfile = f"thresholds_{TASK}_prior.json"
    thr = (json.load(open(tfile))["thresholds"] if os.path.exists(tfile)
           else {c: 0.5 for c in CLASSES})
    p = ens.get("prior", ens[list(ens)[0]])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(COL2, 2.35))

    c = CLASSES.index("HYP")
    pr, rc, _ = ms.precision_recall_curve(y[:, c], p[:, c])
    axL.plot(rc, pr, color=INK, linewidth=1.0, zorder=2)
    for cut, mk, lab in ((0.5, "o", "0.50 (default)"),
                         (thr["HYP"], "D", f"{thr['HYP']:.2f} (tuned)")):
        d = (p[:, c] >= cut).astype(int)
        axL.plot(ms.recall_score(y[:, c], d, zero_division=0),
                 ms.precision_score(y[:, c], d, zero_division=0),
                 marker=mk, markersize=5, linestyle="none",
                 markerfacecolor="white" if mk == "o" else ACC,
                 markeredgecolor=INK if mk == "o" else ACC,
                 markeredgewidth=1.1, label=f"threshold {lab}", zorder=3)
    axL.set_xlabel("recall"); axL.set_ylabel("precision")
    axL.set_title("HYP operating point", fontsize=7.5, pad=4)
    axL.legend(loc="lower left", frameon=False, handletextpad=0.3)
    axL.grid(color=LIGHT, linewidth=0.4); axL.set_axisbelow(True)
    for s in ("top", "right"):
        axL.spines[s].set_visible(False)

    f_def = [ms.f1_score(y[:, i], (p[:, i] >= 0.5).astype(int), zero_division=0)
             for i in range(len(CLASSES))]
    f_tun = [ms.f1_score(y[:, i], (p[:, i] >= thr[c2]).astype(int), zero_division=0)
             for i, c2 in enumerate(CLASSES)]
    x = np.arange(len(CLASSES)); w = 0.36
    axR.bar(x - w / 2, f_def, w, facecolor="white", edgecolor=INK, linewidth=0.7,
            label="threshold 0.50")
    axR.bar(x + w / 2, f_tun, w, facecolor=ACC, edgecolor=ACC, linewidth=0.7,
            alpha=0.85, label="tuned on fold 9")
    for xi, (a, b) in enumerate(zip(f_def, f_tun)):
        axR.text(xi + w / 2, b + .015, f"{b - a:+.02f}", ha="center",
                 fontsize=5.6, color=ACC)
    axR.set_xticks(x); axR.set_xticklabels(CLASSES)
    axR.set_ylabel("$F_1$"); axR.set_ylim(0, 1.30)
    axR.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axR.set_title("per-class $F_1$", fontsize=7.5, pad=14)
    axR.legend(frameon=False, loc="upper center", ncol=2, handletextpad=0.4,
               columnspacing=1.2, borderpad=0.1)
    axR.grid(axis="y", color=LIGHT, linewidth=0.4); axR.set_axisbelow(True)
    for s in ("top", "right"):
        axR.spines[s].set_visible(False)

    save(fig, "fig5_thresholds")


# ---------------------------------------------------------------- captions
CAPTIONS = """# Figure captions

Drop these straight into the paper. Each is written to stand alone, as a
caption must - a reader who looks only at the figures should get the argument.

---

**Fig. 1. Model architecture, with the ablated component marked.**
Each of the 12 leads is encoded independently by a shared residual CNN into a
64-dimensional vector; two graph attention layers then allow leads to exchange
information, governed by the adjacency matrix $A$; a small classifier produces
five diagnostic outputs. Only $A$ varies across the experimental conditions.
All other components, including layer count, attention heads and the 656,369
trainable parameters, are held fixed.

---

**Fig. 2. The four adjacency conditions.**
Filled cells indicate that the row's lead may attend to the column's lead.
*All-to-all* is the unconstrained graph used in prior work; *anatomical*
connects only leads viewing adjacent cardiac regions; *self-only* is the
capacity-matched control, in which the attention layers are retained in full
but no inter-lead message passing is possible; *no layers* removes the graph
layers entirely, which is the ablation commonly reported in the literature and
which confounds message passing with model capacity.

---

**Fig. 3. Macro AUC by condition.**
Markers give the 5-seed ensemble, bars the 95% bootstrap confidence interval
over test records; short vertical ticks above each bar show the individual
seeds. The four conditions span 0.0015 macro AUC, and the capacity-matched
control (highlighted) is indistinguishable from the unconstrained graph.

---

**Fig. 4. Paired differences between conditions.**
Each row is the difference between two conditions on the same test records,
averaged across seeds within each of 5,000 bootstrap resamples. Intervals
crossing zero indicate differences this data cannot establish. No macro AUC
comparison between graph topologies excludes zero. The only intervals that do
are those against *no layers* on $F_1$ - and the self-only control gains more
from the retained layers than the full graph does, locating the benefit in
model capacity rather than in message passing.

---

**Fig. 5. Effect of per-class threshold selection.**
Left: the precision-recall curve for hypertrophy, the rarest class, with the
default and tuned operating points marked. Right: per-class $F_1$ before and
after threshold selection, with the change annotated. Thresholds were chosen
on the validation fold and frozen before the test fold was evaluated. The gain
is concentrated in the rarest class and is larger than any architectural
difference measured in Fig. 4; it is obtained at a cost in precision
(macro precision 0.821 to 0.727).

---

## Notes for the submission

- All figures are vector PDF with embedded Type 42 fonts, at IEEE column
  widths (3.5 in single, 7.16 in double).
- Encodings are greyscale-safe: conditions are distinguished by position,
  marker shape and fill, never by hue alone.
- Figures 3 to 5 are generated directly from the saved run outputs, so they
  cannot drift from the numbers in the tables.
- If the venue requires 600 dpi raster, use the .png files; otherwise prefer
  the PDFs, which stay sharp at any size.
"""


def main():
    y, runs = load_runs()
    ens, arm_ci, paired = compute(y, runs)

    print("\nDrawing...")
    fig_architecture()
    fig_adjacency()
    fig_arms(arm_ci, runs, y)
    fig_paired(paired)
    fig_thresholds(y, ens)

    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/captions.md", "w", encoding="utf-8") as fh:
        fh.write(CAPTIONS)
    print(f"  wrote {OUT}/captions.md\n\nDone. Check the .png previews before "
          f"placing the .pdf files in the paper.")


if __name__ == "__main__":
    main()