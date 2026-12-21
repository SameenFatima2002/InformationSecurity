# Report mapping: Table V, Fig. 2, Eqs. 6-11
import numpy as np, pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import lightgbm as lgb
from common import *

df = load()
prep = Prep(df)
dev, hold, folds = get_splits(df)
A = {}

# ---------- audit ----------
num = prep.num
A["n"] = len(df); A["n_legit"] = int((df.y == 0).sum()); A["n_phish"] = int((df.y == 1).sum())
A["n_columns"] = df.shape[1] - 1  # without helper y
A["n_inputs"] = len(prep.features)
A["missing"] = int(df.isna().sum().sum()); A["dup_rows"] = int(df.drop(columns="y").duplicated().sum())
dupmask = df.URL.duplicated(keep=False)
A["dup_urls"] = int(df.URL[dupmask].nunique()); A["dup_url_rows"] = int(dupmask.sum())
A["dup_conflict"] = int((df[dupmask].groupby("URL").label.nunique() > 1).sum())
binc = [c for c in num if is_binary(df[c])]
A["n_binary"] = len(binc); A["n_continuous"] = len(num) - len(binc) + 1  # + TLDFreq
A["n_log"] = len(prep.logc); A["log_cols"] = prep.logc
vc = df.TLD.value_counts()
A["n_tld"] = int(len(vc)); A["com_share"] = float(vc.iloc[0] / len(df) * 100); A["tld_lt10"] = int((vc < 10).sum()); A["tld_once"] = int((vc == 1).sum())
out_share = {}
for c in num:
    if c in binc: continue
    q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
    out_share[c] = float(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).mean() * 100)
A["iqr_median"] = float(np.median(list(out_share.values())))
A["iqr_max_feat"] = max(out_share, key=out_share.get); A["iqr_max"] = out_share[A["iqr_max_feat"]]
A["iqr_NoOfEmptyRef"] = out_share.get("NoOfEmptyRef")
A["dev_n"] = len(dev); A["hold_n"] = len(hold)
A["dev_phish_pct"] = float(df.y.values[dev].mean() * 100); A["hold_phish_pct"] = float(df.y.values[hold].mean() * 100)
# hold-out URL overlap with dev
A["url_overlap_dev_hold"] = int(len(set(df.URL.values[dev]) & set(df.URL.values[hold])))

# ---------- univariate effect sizes (all data) ----------
X = pd.DataFrame(np.column_stack([prep.Xnum, df.TLD.map(vc / len(df)).values]), columns=prep.features)
y = df.y.values
rows = []
for c in prep.features:
    a, b = X.loc[y == 1, c].values, X.loc[y == 0, c].values  # phish, legit
    if c in binc:
        ct = pd.crosstab(X[c], y).values
        chi2, p, _, _ = stats.chi2_contingency(ct)
        eff = np.sqrt(chi2 / len(X))  # phi
        sign = np.sign(a.mean() - b.mean())
        rows.append((c, "binary", p, eff, sign * eff))
    else:
        U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        r = 2 * U / (len(a) * len(b)) - 1  # rank-biserial, positive => phishing higher
        rows.append((c, "continuous", p, abs(r), r))
eff = pd.DataFrame(rows, columns=["feature", "type", "p", "effect", "signed"]).sort_values("effect", ascending=False)
eff.to_csv(f"{OUT}/effect_sizes.csv", index=False)
A["n_sig"] = int((eff.p < 0.05).sum()); A["n_eff05"] = int((eff.effect >= 0.5).sum())
A["top_effect"] = eff.head(15)[["feature", "effect", "signed"]].values.tolist()

# ---------- MI and RF importance on dev ----------
Xd, (Xh,) = prep.build(dev, [hold]); yd, yh = y[dev], y[hold]
sub = np.random.RandomState(SEED).choice(len(dev), 60000, replace=False)
mi = mutual_info_classif(Xd[sub], yd[sub], random_state=SEED)
rf = RandomForestClassifier(n_estimators=100, n_jobs=2, random_state=SEED).fit(Xd[sub], yd[sub])
imp = pd.DataFrame({"feature": prep.features, "mi": mi, "rf": rf.feature_importances_})
imp.to_csv(f"{OUT}/mi_rf.csv", index=False)
A["top5_mi"] = imp.sort_values("mi", ascending=False).feature.head(5).tolist()
A["top5_rf"] = imp.sort_values("rf", ascending=False).feature.head(5).tolist()

# ---------- compact feature sets -> LightGBM hold-out F1 ----------
def lgbm(): return lgb.LGBMClassifier(random_state=SEED, n_jobs=2, verbose=-1)
def evalset(cols):
    idx = [prep.features.index(c) for c in cols]
    m = lgbm().fit(Xd[:, idx], yd); p = m.predict(Xh[:, idx]); return metrics(yh, p)["f1"]
topk = 20
sets = {"all": prep.features,
        "top20_mi": imp.sort_values("mi", ascending=False).feature.head(topk).tolist(),
        "top20_rf": imp.sort_values("rf", ascending=False).feature.head(topk).tolist()}
sc = StandardScaler().fit(Xd[sub])
rfe = RFE(LogisticRegression(max_iter=300), n_features_to_select=topk, step=5).fit(sc.transform(Xd[sub]), yd[sub])
sets["rfe20"] = [f for f, k in zip(prep.features, rfe.support_) if k]
corr = pd.DataFrame(Xd[sub], columns=prep.features).corr().abs()
drop = set()
for i, a in enumerate(prep.features):
    if a in drop: continue
    for b in prep.features[i + 1:]:
        if b not in drop and corr.loc[a, b] > 0.9: drop.add(b)
sets["corr_filtered"] = [f for f in prep.features if f not in drop]
A["corr_dropped"] = sorted(drop); A["n_corr_dropped"] = len(drop)
A["compact_f1"] = {k: evalset(v) for k, v in sets.items()}
A["compact_sets"] = sets

# ---------- PCA ----------
Z = StandardScaler().fit_transform(Xd)
pca = PCA().fit(Z); cum = np.cumsum(pca.explained_variance_ratio_)
A["pca90"] = int(np.argmax(cum >= .90) + 1); A["pca95"] = int(np.argmax(cum >= .95) + 1); A["pc1"] = float(pca.explained_variance_ratio_[0] * 100)

# correlation matrix for the optional heat-map
X.corr().to_csv(f"{OUT}/corr.csv")
save("s1_audit", A)
print(json.dumps({k: v for k, v in A.items() if k not in ("log_cols", "compact_sets", "top_effect", "corr_dropped")}, indent=1, default=float))
print(A["top_effect"][:8]); print(A["log_cols"]); print(A["corr_dropped"])
