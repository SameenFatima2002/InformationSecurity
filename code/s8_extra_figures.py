"""Step 8 - four additional figures that explain the results (they do not change any earlier number).

Fig. 6  ROC (log-FPR) and precision-recall curves of all nine models on the untouched hold-out set
Fig. 7  confusion matrices of four representative models (where do the remaining errors sit?)
Fig. 3  class-wise distributions of the four most discriminative features (why the task is easy)
Fig. 4  correlation heat-map of the top-12 features + PCA cumulative explained variance (feature redundancy)

Needs the outputs of step 1 (effect_sizes.csv, corr.csv).  All models use the default settings of step 2
(KNN and SVM use the same 30,000-row training sub-sample as in step 2), seed 42, trained on the development part only.
Outputs: out/fig3.png, fig4.png, fig6.png, fig7.png (file number = figure number in the report) and out/s8_extra.json
"""
import numpy as np, pandas as pd, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, roc_auc_score, average_precision_score
import xgboost as xgb, lightgbm as lgb
from common import *

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 260})
df = load(); prep = Prep(df); dev, hold, folds = get_splits(df); y = prep.y
F = prep.features
Xd, (Xh,) = prep.build(dev, [hold]); yd, yh = y[dev], y[hold]
sub = np.random.RandomState(SEED).choice(len(dev), 30000, replace=False)   # same sub-sample rule as step 2

MODELS = {
    "LogReg": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), False),
    "DecisionTree": (DecisionTreeClassifier(random_state=SEED), False),
    "NaiveBayes": (GaussianNB(), False),
    "KNN": (make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=2)), True),
    "SVM": (make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0)), True),
    "RandomForest": (RandomForestClassifier(n_estimators=100, n_jobs=2, random_state=SEED), False),
    "XGBoost": (xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.3, n_jobs=2, random_state=SEED, tree_method="hist", verbosity=0), False),
    "LightGBM": (lgb.LGBMClassifier(random_state=SEED, n_jobs=2, verbose=-1), False),
    "MLP": (make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=200, random_state=SEED)), False),
}
score, pred = {}, {}
for n, (m, small) in MODELS.items():
    m.fit(Xd[sub], yd[sub]) if small else m.fit(Xd, yd)
    pred[n] = m.predict(Xh)
    score[n] = m.predict_proba(Xh)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(Xh)
    print("fit", n, flush=True)

STY = {"LogReg": ("#2ca02c", "-"), "DecisionTree": ("#8c564b", "-"), "NaiveBayes": ("#7f7f7f", "-"), "KNN": ("#ff7f0e", "-"), "SVM": ("#e377c2", "--"),
       "RandomForest": ("#d62728", "-"), "XGBoost": ("#9467bd", "--"), "LightGBM": ("#1f77b4", "-"), "MLP": ("#17becf", "--")}
S = {}   # numbers quoted in the report

# ---------- Fig 6 : ROC (log FPR) + PR ----------
fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 4.5))
for n in MODELS:
    c, ls = STY[n]
    fpr, tpr, _ = roc_curve(yh, score[n]); a.plot(np.maximum(fpr, 1e-5), tpr, color=c, ls=ls, lw=1.1, label=n)
    p, r, _ = precision_recall_curve(yh, score[n]); b.plot(r, p, color=c, ls=ls, lw=1.1, label=n)
    S.setdefault("auc", {})[n] = [float(roc_auc_score(yh, score[n])), float(average_precision_score(yh, score[n]))]
a.set_xscale("log"); a.set_xlim(1e-5, 1); a.set_ylim(0.98, 1.0015); a.grid(alpha=.25)
a.set_xlabel("False-positive rate (log scale)"); a.set_ylabel("True-positive rate (recall)"); a.set_title("(a) ROC curves, hold-out set")
b.set_xlim(0.98, 1.0005); b.set_ylim(0.996, 1.0005); b.grid(alpha=.25)
b.set_xlabel("Recall"); b.set_ylabel("Precision"); b.set_title("(b) Precision-recall curves, hold-out set")
a.legend(ncol=3, frameon=False, loc="lower right", fontsize=5.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig6.png"); plt.close(fig)

# ---------- Fig 7 : confusion matrices ----------
show = ["NaiveBayes", "KNN", "LogReg", "LightGBM"]
fig, axs = plt.subplots(2, 2, figsize=(3.4, 3.3))
for ax, n in zip(axs.ravel(), show):
    cm = confusion_matrix(yh, pred[n], labels=[0, 1]); cmn = cm / cm.sum(1, keepdims=True)
    S.setdefault("cm", {})[n] = cm.tolist()
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=7, color="white" if cmn[i, j] > .5 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["legit", "phish"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["legit", "phish"])
    ax.set_title(n, fontsize=7); ax.set_xlabel("predicted"); ax.set_ylabel("actual")
    for sp in ax.spines.values(): sp.set_visible(True)
fig.tight_layout(); fig.savefig(f"{OUT}/fig7.png"); plt.close(fig)

# ---------- Fig 3 : class-wise distributions of the top-4 features ----------
eff = pd.read_csv(f"{OUT}/effect_sizes.csv")
top4 = eff.feature.head(4).tolist()
X = pd.DataFrame(prep.Xnum, columns=prep.num)
fig, axs = plt.subplots(2, 2, figsize=(3.4, 3.1))
for ax, f in zip(axs.ravel(), top4):
    v = X[f].values; lo, hi = np.percentile(v, [0.5, 99.5]); bins = np.linspace(lo, hi, 36)
    ax.hist(v[y == 0], bins=bins, density=True, alpha=.65, color="#2471a3", label="legitimate")
    ax.hist(v[y == 1], bins=bins, density=True, alpha=.65, color="#c0392b", label="phishing")
    ax.set_title(f + (" (log1p)" if f in prep.logc else ""), fontsize=6.5); ax.set_yticks([]); ax.grid(alpha=.2)
    S.setdefault("medians", {})[f] = [float(np.median(df[f][y == 0])), float(np.median(df[f][y == 1]))]
axs[0, 0].legend(frameon=False, fontsize=5.5)
fig.suptitle("Class-wise distribution of the four strongest features", fontsize=7.5, y=0.995)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3.png"); plt.close(fig)

# ---------- Fig 4 : correlation heat-map (top-12) + PCA ----------
C = pd.read_csv(f"{OUT}/corr.csv", index_col=0)
t12 = eff.feature.head(12).tolist(); Cm = C.loc[t12, t12]
iu = np.triu_indices(12, 1); S["corr_max_top12"] = float(np.abs(Cm.values[iu]).max()); S["corr_mean_top12"] = float(np.abs(Cm.values[iu]).mean())
pca = PCA().fit(StandardScaler().fit_transform(Xd)); cum = np.cumsum(pca.explained_variance_ratio_)
S["pca90"] = int(np.argmax(cum >= .90) + 1); S["pca95"] = int(np.argmax(cum >= .95) + 1); S["pc1"] = float(pca.explained_variance_ratio_[0] * 100)
fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 4.8), gridspec_kw=dict(height_ratios=[1.45, 1]))
im = a.imshow(Cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
a.set_xticks(range(12)); a.set_yticks(range(12)); a.set_xticklabels(t12, rotation=60, ha="right", fontsize=5.5); a.set_yticklabels(t12, fontsize=5.5)
for i in range(12):
    for j in range(12): a.text(j, i, f"{Cm.values[i, j]:.1f}", ha="center", va="center", fontsize=4.5, color="white" if abs(Cm.values[i, j]) > .6 else "black")
for sp in a.spines.values(): sp.set_visible(True)
cb = fig.colorbar(im, ax=a, fraction=.04, pad=.02); cb.ax.tick_params(labelsize=5.5)
a.set_title("(a) Pearson correlation of the 12 strongest features")
k = np.arange(1, len(cum) + 1)
b.plot(k, cum * 100, "-o", ms=2.5, color="#1f77b4", lw=1.2)
for thr, c in ((90, "#d62728"), (95, "#2ca02c")):
    kk = int(np.argmax(cum * 100 >= thr) + 1); b.axhline(thr, color=c, ls=":", lw=1); b.axvline(kk, color=c, ls=":", lw=1)
    b.text(kk + 1.2 if thr == 95 else kk - 1.2, thr - 15, f"{thr}% at {kk} PCs", color=c, fontsize=6, ha="left" if thr == 95 else "right")
b.set_xlabel("Number of principal components"); b.set_ylabel("Cumulative explained variance (%)"); b.grid(alpha=.25)
b.set_title("(b) PCA of the 51 standardised model inputs"); b.set_ylim(0, 102)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4.png"); plt.close(fig)

save("s8_extra", S)
print(json.dumps(S, indent=1))
