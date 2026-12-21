# Report mapping: Algorithm 6 (SHAP/permutation/agreement), Eqs. 31-36
import numpy as np, pandas as pd, pickle
import lightgbm as lgb, shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from common import *

df = load(); prep = Prep(df); dev, hold, folds = get_splits(df); y = prep.y
F = prep.features
Xd, (Xh,) = prep.build(dev, [hold]); yd, yh = y[dev], y[hold]
m = lgb.LGBMClassifier(random_state=SEED, n_jobs=2, verbose=-1).fit(Xd, yd)
rs = np.random.RandomState(SEED)
si = rs.choice(len(Xh), 5000, replace=False)
Xs = pd.DataFrame(Xh[si], columns=F)
sv = shap.TreeExplainer(m).shap_values(Xs)
if isinstance(sv, list): sv = sv[1]
sv = np.asarray(sv)
if sv.ndim == 3: sv = sv[:, :, 1]
mabs = pd.Series(np.abs(sv).mean(0), index=F).sort_values(ascending=False)
share = mabs / mabs.sum()
np.save(f"{OUT}/shap_values.npy", sv); Xs.to_csv(f"{OUT}/shap_X.csv", index=False)

pi_idx = rs.choice(len(Xh), 15000, replace=False)
pi = permutation_importance(m, pd.DataFrame(Xh[pi_idx], columns=F), yh[pi_idx], scoring="neg_log_loss", n_repeats=3, random_state=SEED, n_jobs=1)
perm = pd.Series(pi.importances_mean, index=F).sort_values(ascending=False)
gain = pd.read_csv(f"{OUT}/lgbm_gain.csv", index_col=0)["gain"]
eff = pd.read_csv(f"{OUT}/effect_sizes.csv").set_index("feature")["effect"]
def rho(a, b): return float(spearmanr(a.loc[F], b.loc[F])[0])
# directions: correlation between feature value and its SHAP value for the top features
dirs = {}
for f in mabs.index[:8]:
    j = F.index(f); dirs[f] = float(np.corrcoef(Xs[f].values, sv[:, j])[0, 1])
# stability: top-10 set in five disjoint 1000-page chunks
tops = []
for c in range(5):
    sl = slice(c * 1000, (c + 1) * 1000)
    tops.append(set(pd.Series(np.abs(sv[sl]).mean(0), index=F).sort_values(ascending=False).index[:10]))
jac = [len(a & b) / len(a | b) for i, a in enumerate(tops) for b in tops[i + 1:]]
R = dict(shap_top=mabs.head(10).to_dict(), shap_share_top=share.head(10).to_dict(), share_top1=float(share.iloc[0]), share_top3=float(share.iloc[:3].sum()),
         perm_top=perm.head(8).to_dict(), perm_nonzero=int((perm > 1e-5).sum()), perm_nonzero_feats=perm[perm > 1e-5].index.tolist(),
         rho_shap_gain=rho(mabs, gain), rho_shap_perm=rho(mabs, perm), rho_shap_eff=rho(mabs, eff), jaccard_mean=float(np.mean(jac)), jaccard_min=float(np.min(jac)),
         directions=dirs)
save("s6_shap", R)
print(json.dumps(R, indent=1))
