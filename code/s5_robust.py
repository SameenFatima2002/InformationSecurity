# Report mapping: Algorithm 5 (noise and evasion), Eqs. 28-30
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from common import *

df = load(); prep = Prep(df); dev, hold, folds = get_splits(df); y = prep.y
F = prep.features
Xd, (Xh,) = prep.build(dev, [hold]); yd, yh = y[dev], y[hold]
gain = pd.read_csv(f"{OUT}/lgbm_gain.csv", index_col=0)["gain"]
rank = list(gain.index)
URL_F = ["URLLength", "DomainLength", "IsDomainIP", "TLDFreq", "TLDLegitimateProb", "TLDLength", "URLSimilarityIndex",
         "CharContinuationRate", "URLCharProb", "NoOfSubDomain", "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
         "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL", "NoOfEqualsInURL", "NoOfQMarkInURL",
         "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS"]
content_rank = [f for f in rank if f not in URL_F]

models = {
 "LightGBM": lgb.LGBMClassifier(random_state=SEED, n_jobs=2, verbose=-1),
 "Random forest": RandomForestClassifier(n_estimators=100, n_jobs=2, random_state=SEED),
 "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
 "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=200, random_state=SEED)),
}
for n, m in models.items(): m.fit(Xd, yd); print("fit", n, flush=True)

binary = np.array([set(np.unique(Xd[:, j])).issubset({0.0, 1.0}) for j in range(Xd.shape[1])])
sd = Xd.std(0); lo, hi = Xd.min(0), Xd.max(0)
LEVELS = [("L0", 0.0, 0.0), ("L1", 0.1, 0.01), ("L2", 0.25, 0.03), ("L3", 0.5, 0.05), ("L4", 1.0, 0.10), ("L5", 2.0, 0.20)]

def perturb(X, sig, flip, rs):
    Z = X.copy()
    if sig > 0:
        noise = rs.normal(size=Z.shape) * sd * sig
        Z[:, ~binary] = Z[:, ~binary] + noise[:, ~binary]
    if flip > 0:
        fm = rs.rand(*Z.shape) < flip
        fm[:, ~binary] = False
        Z[fm] = 1 - Z[fm]
    return np.clip(Z, lo, hi)

noise = {n: {} for n in models}
for lvl, sig, flip in LEVELS:
    for n, m in models.items():
        reps = []
        for r in range(3):
            rs = np.random.RandomState(SEED + r)
            Z = perturb(Xh, sig, flip, rs) if lvl != "L0" else Xh
            reps.append(metrics(yh, m.predict(Z)))
        noise[n][lvl] = {k: float(np.mean([x[k] for x in reps])) for k in ("f1", "recall", "precision", "fpr")}
        print(lvl, n, {k: round(v, 4) for k, v in noise[n][lvl].items()}, flush=True)

# targeted evasion: phishing pages of hold-out get legit-median values for the top-k features
med_legit = np.median(Xd[yd == 0], axis=0)
ph_idx = np.where(yh == 1)[0]
def evade(cols):
    Z = Xh[ph_idx].copy()
    for c in cols: Z[:, F.index(c)] = med_legit[F.index(c)]
    return Z
evasion = {n: {} for n in models}; evasion_content = {n: {} for n in models}
for n, m in models.items():
    for k in range(0, 6):
        evasion[n][k] = float(m.predict(evade(rank[:k])).mean())          # recall (all are phishing)
        evasion_content[n][k] = float(m.predict(evade(content_rank[:k])).mean())
    print("evasion", n, evasion[n], evasion_content[n][5], flush=True)
save("s5_robust", dict(levels=LEVELS, noise=noise, evasion=evasion, evasion_content=evasion_content, rank=rank[:6], content_rank=content_rank[:6],
                       legit_median={c: float(med_legit[F.index(c)]) for c in rank[:5]},
                       urlsim_legit_share_100=float((Xd[yd == 0][:, F.index("URLSimilarityIndex")] == 100).mean())))
