import time, numpy as np
from scipy.stats import skew, kurtosis
from sklearn import metrics as ms
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
import ptbxl_train as P

assert not P.QUICK, "Set QUICK = False in ptbxl_train.py first"
root = P.find_root()
df = P.load_meta(root)
X, ok = P.load_signals(root, df)
df, X = df[ok], X[ok]
fold = df.strat_fold.values
tr, va, te = fold <= 8, fold == 9, fold == 10
y = LabelEncoder().fit_transform(df.label.values)

mu = X[tr].mean(axis=(0, 2), keepdims=True)
sd = X[tr].std(axis=(0, 2), keepdims=True) + 1e-6
X = (X - mu) / sd

F = np.concatenate([X.mean(2), X.std(2), X.min(2), X.max(2),
                    skew(X, axis=2), kurtosis(X, axis=2),
                    X[:, :, ::25].reshape(len(X), -1)], axis=1)
F = np.nan_to_num(F)
sc = StandardScaler().fit(F[tr])
F = sc.transform(F)

models = {
    "KNN": KNeighborsClassifier(15),
    "Decision Tree": DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=42),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(300, n_jobs=-1, class_weight="balanced", random_state=42),
    "MLP": MLPClassifier((256, 128), early_stopping=True, max_iter=200, random_state=42),
}
print(f"{'Model':<15}{'Acc':>7}{'Prec':>7}{'Rec':>7}{'F1':>7}{'AUC':>8}")
for name, m in models.items():
    t0 = time.time()
    m.fit(F[tr], y[tr])
    pt = m.predict_proba(F[te]); pr = pt.argmax(1)
    print(f"{name:<15}"
          f"{ms.accuracy_score(y[te], pr)*100:7.1f}"
          f"{ms.precision_score(y[te], pr, average='macro', zero_division=0)*100:7.1f}"
          f"{ms.recall_score(y[te], pr, average='macro', zero_division=0)*100:7.1f}"
          f"{ms.f1_score(y[te], pr, average='macro', zero_division=0)*100:7.1f}"
          f"{ms.roc_auc_score(y[te], pt, multi_class='ovr', average='macro'):8.3f}"
          f"   ({time.time()-t0:.0f}s)")