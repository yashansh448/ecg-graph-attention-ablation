import os, ast, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wfdb
from sklearn import metrics as ms

# ================= SETTINGS =================
# TASK, GRAPH_MODE, SEED and QUICK can also be set from PowerShell, e.g.
#   $env:GRAPH_MODE="identity"; $env:SEED=1; python ptbxl_train.py
QUICK       = os.environ.get("QUICK", "0") == "1"      # small fast test run
TASK        = os.environ.get("TASK", "multilabel")     # "multilabel" = standard benchmark task (all records)
                                                       # "single"     = old task (records with exactly one superclass)
GRAPH_MODE  = os.environ.get("GRAPH_MODE", "gat")      # "gat"      = leads exchange information
                                                       # "identity" = SAME layers, but each lead only sees itself (fair control)
                                                       # "none"     = GAT layers skipped (old ablation)
GRAPH_TYPE  = "prior" if GRAPH_MODE == "prior" else "full"   # set by GRAPH_MODE, not by hand
SEED        = int(os.environ.get("SEED", 42))
EPOCHS_FULL = 30
EPOCHS_QUICK = 8
BATCH       = 32
LR          = 2e-3
D           = 64       # node feature size
CROP        = 800      # random crop length in training (full 1000 at test)
# ============================================

assert TASK in ("multilabel", "single"), "TASK must be 'multilabel' or 'single'"
assert GRAPH_MODE in ("gat", "identity", "none", "prior"), "GRAPH_MODE must be 'gat', 'identity', 'none' or 'prior'"
CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]

torch.manual_seed(SEED); np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
torch.backends.cudnn.benchmark = True
print(f"Device: {device} | TASK={TASK} GRAPH_MODE={GRAPH_MODE} GRAPH_TYPE={GRAPH_TYPE} "
      f"SEED={SEED} QUICK={QUICK}")


# ---------------- data ----------------
def find_root():
    for r, _, files in os.walk("./data"):
        if "ptbxl_database.csv" in files:
            return r
    sys.exit("ptbxl_database.csv not found under ./data")


def load_meta(root):
    df = pd.read_csv(os.path.join(root, "ptbxl_database.csv"), index_col="ecg_id")
    df["scp_codes"] = df.scp_codes.apply(ast.literal_eval)
    agg = pd.read_csv(os.path.join(root, "scp_statements.csv"), index_col=0)
    agg = agg[agg.diagnostic == 1]
    sup = lambda d: sorted({agg.loc[k, "diagnostic_class"] for k in d if k in agg.index}
                           & set(CLASSES))
    df["super"] = df.scp_codes.apply(sup)
    if TASK == "single":
        df = df[df["super"].apply(len) == 1].copy()      # exactly one superclass
        df["label"] = df["super"].apply(lambda s: s[0])
    else:
        df = df[df["super"].apply(len) >= 1].copy()      # every record with a diagnostic label
    if QUICK:
        parts = []
        for mask, n in [(df.strat_fold <= 8, 3000), (df.strat_fold == 9, 600), (df.strat_fold == 10, 600)]:
            sub = df[mask]
            parts.append(sub.sample(min(n, len(sub)), random_state=42))
        df = pd.concat(parts)
    return df


def load_signals(root, df):
    tag = ("quick" if QUICK else "full") + ("" if TASK == "single" else "_ml")
    cache = os.path.join(root, f"cache_100hz_{tag}.npz")
    ids = df.index.values
    if os.path.exists(cache):
        z = np.load(cache)
        if len(z["ids"]) == len(ids) and (z["ids"] == ids).all():
            print("Loaded cached signals")
            return z["X"], z["ok"]
    X = np.zeros((len(df), 12, 1000), np.float32)
    ok = np.ones(len(df), bool)
    t0 = time.time()
    for i, fn in enumerate(df.filename_lr.values):
        try:
            sig, _ = wfdb.rdsamp(os.path.join(root, fn))
            X[i] = np.nan_to_num(sig.T)
        except Exception:
            ok[i] = False
        if (i + 1) % 2000 == 0:
            print(f"  read {i+1}/{len(df)}  ({time.time()-t0:.0f}s)")
    np.savez(cache, ids=ids, X=X, ok=ok)
    return X, ok


def make_labels(df):
    if TASK == "single":
        return np.array([CLASSES.index(l) for l in df.label.values], dtype=np.int64)
    Y = np.zeros((len(df), len(CLASSES)), np.float32)
    for i, s in enumerate(df["super"].values):
        for c in s:
            Y[i, CLASSES.index(c)] = 1.0
    return Y


# ---------------- model ----------------
class SE(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        h = max(c // r, 4)
        self.fc = nn.Sequential(nn.Linear(c, h), nn.ReLU(), nn.Linear(h, c), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean(-1)).unsqueeze(-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False); self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False);     self.b2 = nn.BatchNorm1d(cout)
        self.se = SE(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        o = F.relu(self.b1(self.c1(x)))
        o = self.se(self.b2(self.c2(o)))
        return F.relu(o + (x if self.sc is None else self.sc(x)))


class LeadEncoder(nn.Module):
    """One CNN shared across all leads -> one feature vector per lead."""
    def __init__(self, d):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, 32, 15, 2, 7, bias=False), nn.BatchNorm1d(32), nn.ReLU())
        self.blocks = nn.Sequential(
            ResBlock(32, 32, 1), ResBlock(32, 64, 2),
            ResBlock(64, 128, 2), ResBlock(128, 128, 2),
        )
        self.proj = nn.Sequential(nn.Linear(256, d), nn.LayerNorm(d))

    def forward(self, x):                       # x: (B, 12, T)
        B, L, T = x.shape
        f = self.blocks(self.stem(x.reshape(B * L, 1, T)))
        f = torch.cat([f.mean(-1), f.amax(-1)], dim=1)
        return self.proj(f).view(B, L, -1)


class GATLayer(nn.Module):
    def __init__(self, d, heads=4, drop=0.2):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.W = nn.Linear(d, d, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, self.dh))
        self.a_dst = nn.Parameter(torch.empty(heads, self.dh))
        nn.init.xavier_uniform_(self.a_src); nn.init.xavier_uniform_(self.a_dst)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, adj):                  # x: (B, N, d), adj: (N, N)
        B, N, _ = x.shape
        h = self.W(x).view(B, N, self.h, self.dh)
        s = (h * self.a_src).sum(-1)            # (B, N, H)
        t = (h * self.a_dst).sum(-1)
        e = F.leaky_relu(s.unsqueeze(2) + t.unsqueeze(1), 0.2).float()   # (B, N, N, H)
        e = e.masked_fill(adj.view(1, N, N, 1) == 0, -1e9)
        a = self.drop(F.softmax(e, dim=2)).to(h.dtype)
        out = torch.einsum("bijh,bjhd->bihd", a, h).reshape(B, N, -1)
        x = self.n1(x + self.drop(out))
        return self.n2(x + self.drop(self.ff(x)))


class ECGGraphNet(nn.Module):
    def __init__(self, n_classes, adj, use_graph=True, d=64):
        super().__init__()
        self.enc = LeadEncoder(d)
        self.lead_emb = nn.Parameter(torch.randn(12, d) * 0.02)
        self.use_graph = use_graph
        self.gats = nn.ModuleList([GATLayer(d), GATLayer(d)]) if use_graph else nn.ModuleList()
        self.register_buffer("adj", adj)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(12 * d, 128),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_classes),
        )

    def forward(self, x):
        z = self.enc(x) + self.lead_emb
        for g in self.gats:
            z = g(z, self.adj)
        return self.head(z)


@torch.no_grad()
def predict_proba(model, X, bs=128):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            lo = model(X[i:i + bs].to(device)).float()
        out.append((torch.sigmoid(lo) if TASK == "multilabel" else F.softmax(lo, 1)).cpu())
    return torch.cat(out).numpy()


def val_score(y, p):
    """Model-selection score on the validation fold."""
    if TASK == "multilabel":
        return ms.roc_auc_score(y, p, average="macro")
    return ms.f1_score(y, p.argmax(1), average="macro", zero_division=0)


# ---------------- main ----------------
if __name__ == "__main__":
    root = find_root()
    print("PTB-XL folder:", root)
    df = load_meta(root)
    X, ok = load_signals(root, df)
    df, X = df[ok], X[ok]
    print(f"Usable records: {len(df)}  (skipped unreadable: {(~ok).sum()})")

    fold = df.strat_fold.values
    tr, va, te = fold <= 8, fold == 9, fold == 10      # official patient-wise split

    mu = X[tr].mean(axis=(0, 2), keepdims=True)
    sd = X[tr].std(axis=(0, 2), keepdims=True) + 1e-6
    X -= mu; X /= sd

    y = make_labels(df)
    ytr, yva, yte = y[tr], y[va], y[te]
    n_classes = len(CLASSES)
    print("Classes:", CLASSES)
    print("Train/Val/Test:", tr.sum(), va.sum(), te.sum())
    if TASK == "single":
        print("Test class counts:", dict(zip(CLASSES, np.bincount(yte, minlength=n_classes))))
        print(f"Majority baseline (test): {np.bincount(yte).max() / len(yte):.2%}")
    else:
        print("Test positives per class:", dict(zip(CLASSES, yte.sum(0).astype(int))))

    Xtr, Xva, Xte = [torch.from_numpy(X[m]) for m in (tr, va, te)]
    ytr_t = torch.from_numpy(ytr)

    prior = np.array([
        [0,1,1,1,0,0,0,0,1,0,0,0],[1,0,1,1,1,0,0,0,0,1,0,0],[1,1,0,1,1,1,0,0,0,0,1,0],
        [0,1,1,0,1,1,1,0,0,0,0,1],[0,0,1,1,0,1,1,1,0,0,1,0],[0,0,0,1,1,0,1,1,0,1,0,0],
        [0,0,0,0,1,1,0,1,1,0,0,0],[0,0,0,0,0,1,1,0,0,1,0,0],[1,0,0,0,0,0,0,0,0,1,0,1],
        [0,1,1,0,1,0,0,0,1,0,1,0],[0,0,1,1,0,1,0,0,0,1,0,1],[1,0,1,0,1,1,0,0,1,0,1,0]],
        dtype=np.float32)
    if GRAPH_MODE == "identity":
        adj = np.eye(12, dtype=np.float32)              # each lead attends only to itself
    elif GRAPH_MODE == "prior":
        adj = prior.copy()                              # only electrically adjacent leads connect
        np.fill_diagonal(adj, 1.0)
    else:
        adj = np.ones((12, 12), np.float32)             # every lead attends to every lead
        np.fill_diagonal(adj, 1.0)

    model = ECGGraphNet(n_classes, torch.from_numpy(adj), GRAPH_MODE != "none", D).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    if TASK == "single":
        counts = np.bincount(ytr, minlength=n_classes).astype(np.float32)
        w = 1.0 / np.sqrt(counts); w = (w / w.sum() * n_classes).astype(np.float32)
        crit = nn.CrossEntropyLoss(weight=torch.from_numpy(w).to(device), label_smoothing=0.05)
    else:
        crit = nn.BCEWithLogitsLoss()

    EPOCHS = EPOCHS_QUICK if QUICK else EPOCHS_FULL
    steps = max(1, len(Xtr) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * steps, pct_start=0.2)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    score_name = "val_macroAUC" if TASK == "multilabel" else "val_macroF1"

    best, best_state = -1.0, None
    for ep in range(EPOCHS):
        model.train(); t0 = time.time(); tot = 0.0
        perm = torch.randperm(len(Xtr))
        for b in range(steps):
            idx = perm[b * BATCH:(b + 1) * BATCH]
            x = Xtr[idx].to(device); yb = ytr_t[idx].to(device)
            x = x * torch.empty(x.size(0), 1, 1, device=device).uniform_(0.9, 1.1)   # amplitude
            x = x + 0.02 * torch.randn_like(x)                                       # noise
            s = np.random.randint(0, x.size(2) - CROP + 1)
            x = x[:, :, s:s + CROP]                                                  # random crop
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = crit(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        sc = val_score(yva, predict_proba(model, Xva))
        if sc > best:
            best = sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {ep+1:2d}/{EPOCHS}  loss {tot/steps:.4f}  {score_name} {sc:.4f}  ({time.time()-t0:.0f}s)")

    model.load_state_dict(best_state)
    tag = f"{TASK}_{GRAPH_MODE}_seed{SEED}"
    torch.save({"state_dict": best_state, "classes": CLASSES, "mu": mu, "sd": sd, "task": TASK,
                "graph_mode": GRAPH_MODE, "graph_type": GRAPH_TYPE, "d": D}, f"model_{tag}.pth")

    pt = predict_proba(model, Xte)
    if not QUICK:                                   # quick runs use a different test subset
        np.save(f"probs_{tag}.npy", pt)
        np.save(f"y_test_{TASK}.npy", yte)

    print("\n" + "=" * 60)
    print(f"TEST RESULTS  task={TASK}  graph_mode={GRAPH_MODE}  seed={SEED}  quick={QUICK}")
    print("(best epoch chosen on the validation fold)")
    print("=" * 60)
    if TASK == "single":
        pred = pt.argmax(1)
        print(f"Accuracy          : {ms.accuracy_score(yte, pred):.2%}")
        print(f"Balanced accuracy : {ms.balanced_accuracy_score(yte, pred):.2%}")
        print(f"Macro F1          : {ms.f1_score(yte, pred, average='macro', zero_division=0):.2%}")
        print(f"Macro AUC (OvR)   : {ms.roc_auc_score(yte, pt, multi_class='ovr', average='macro'):.4f}")
        print(f"Majority baseline : {np.bincount(yte).max() / len(yte):.2%}")
        print("\nConfusion matrix (rows=true, cols=pred):", CLASSES)
        print(ms.confusion_matrix(yte, pred, labels=list(range(n_classes))))
        print(ms.classification_report(yte, pred, target_names=CLASSES, zero_division=0))
    else:
        aucs = ms.roc_auc_score(yte, pt, average=None)
        print(f"Macro AUC         : {aucs.mean():.4f}")
        for c, a in zip(CLASSES, aucs):
            print(f"  AUC {c:<5}: {a:.4f}")
        pred = (pt >= 0.5).astype(int)
        print(f"Macro F1 @0.5     : {ms.f1_score(yte, pred, average='macro', zero_division=0):.2%}")
        print(ms.classification_report(yte, pred, target_names=CLASSES, zero_division=0))