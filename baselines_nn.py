import os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn import metrics as ms
from sklearn.preprocessing import LabelEncoder
import ptbxl_train as P

assert not P.QUICK, "Set QUICK = False in ptbxl_train.py first"
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1").split(",")]
EPOCHS, BS, dev = 30, 64, P.device

root = P.find_root(); df = P.load_meta(root)
X, ok = P.load_signals(root, df); df, X = df[ok], X[ok]
fold = df.strat_fold.values
tr, va, te = fold <= 8, fold == 9, fold == 10
mu = X[tr].mean(axis=(0, 2), keepdims=True); sd = X[tr].std(axis=(0, 2), keepdims=True) + 1e-6
X = (X - mu) / sd
y = LabelEncoder().fit_transform(df.label.values); n_cls = int(y.max()) + 1
Xtr, Xva, Xte = [torch.from_numpy(X[m]) for m in (tr, va, te)]
ytr = torch.from_numpy(y[tr].astype(np.int64))

class CNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Conv1d(12, 32, 7, 2, 3), nn.BatchNorm1d(32), nn.ReLU(),
                            nn.Conv1d(32, 64, 7, 2, 3), nn.BatchNorm1d(64), nn.ReLU(),
                            nn.Conv1d(64, 128, 7, 2, 3), nn.BatchNorm1d(128), nn.ReLU(),
                            nn.AdaptiveAvgPool1d(1))
        s.h = nn.Linear(128, n_cls)
    def forward(s, x): return s.h(s.f(x).squeeze(-1))

class LSTM(nn.Module):
    def __init__(s):
        super().__init__()
        s.l = nn.LSTM(12, 64, 2, batch_first=True, dropout=0.2)
        s.h = nn.Linear(64, n_cls)
    def forward(s, x):
        o, _ = s.l(x[:, :, ::5].permute(0, 2, 1))
        return s.h(o[:, -1])

class RB(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.a = nn.Conv1d(i, o, 7, st, 3, bias=False); s.b = nn.BatchNorm1d(o)
        s.c = nn.Conv1d(o, o, 7, 1, 3, bias=False); s.d = nn.BatchNorm1d(o)
        s.sc = None if (st == 1 and i == o) else nn.Sequential(nn.Conv1d(i, o, 1, st, bias=False), nn.BatchNorm1d(o))
    def forward(s, x):
        h = s.d(s.c(F.relu(s.b(s.a(x)))))
        return F.relu(h + (x if s.sc is None else s.sc(x)))

class ResNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Conv1d(12, 32, 15, 2, 7, bias=False), nn.BatchNorm1d(32), nn.ReLU(),
                            RB(32, 32, 1), RB(32, 64, 2), RB(64, 128, 2), RB(128, 128, 2),
                            nn.AdaptiveAvgPool1d(1))
        s.h = nn.Linear(128, n_cls)
    def forward(s, x): return s.h(s.f(x).squeeze(-1))

@torch.no_grad()
def proba(m, X):
    m.eval(); out = []
    for i in range(0, len(X), 128):
        out.append(F.softmax(m(X[i:i + 128].to(dev)).float(), 1).cpu())
    return torch.cat(out).numpy()

def run(make, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = make().to(dev)
    cnt = np.bincount(y[tr], minlength=n_cls).astype(np.float32)
    w = 1 / np.sqrt(cnt); w = w / w.sum() * n_cls
    crit = nn.CrossEntropyLoss(weight=torch.from_numpy(w.astype(np.float32)).to(dev), label_smoothing=0.05)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-2)
    best, state = -1, None
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(len(Xtr))
        for b in range(0, len(Xtr) - BS + 1, BS):
            idx = perm[b:b + BS]
            x = Xtr[idx].to(dev); yb = ytr[idx].to(dev)
            x = x * torch.empty(len(x), 1, 1, device=dev).uniform_(0.9, 1.1) + 0.02 * torch.randn_like(x)
            loss = crit(m(x), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        f1 = ms.f1_score(y[va], proba(m, Xva).argmax(1), average="macro", zero_division=0)
        if f1 > best:
            best, state = f1, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state)
    pt = proba(m, Xte); pr = pt.argmax(1)
    return [ms.accuracy_score(y[te], pr) * 100,
            ms.precision_score(y[te], pr, average="macro", zero_division=0) * 100,
            ms.recall_score(y[te], pr, average="macro", zero_division=0) * 100,
            ms.f1_score(y[te], pr, average="macro", zero_division=0) * 100,
            ms.roc_auc_score(y[te], pt, multi_class="ovr", average="macro")]

for name, make in [("CNN", CNN), ("LSTM", LSTM), ("ResNet", ResNet)]:
    t0 = time.time()
    r = np.array([run(make, s) for s in SEEDS])
    print(f"{name:<7} ({len(SEEDS)} seeds) Acc {r[:,0].mean():.1f}±{r[:,0].std():.1f}  "
          f"Prec {r[:,1].mean():.1f}  Rec {r[:,2].mean():.1f}  F1 {r[:,3].mean():.1f}±{r[:,3].std():.1f}  "
          f"AUC {r[:,4].mean():.3f}   ({time.time()-t0:.0f}s)")