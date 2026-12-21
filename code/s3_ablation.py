# Report mapping: Algorithm 3 (feature-group ablation)
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from common import *

df = load(); prep = Prep(df); dev, hold, folds = get_splits(df); y = prep.y
F = prep.features
URL_F = ["URLLength", "DomainLength", "IsDomainIP", "TLDFreq", "TLDLegitimateProb", "TLDLength", "URLSimilarityIndex",
         "CharContinuationRate", "URLCharProb", "NoOfSubDomain", "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
         "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL", "NoOfEqualsInURL", "NoOfQMarkInURL",
         "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS"]
CONTENT_F = [f for f in F if f not in URL_F]
assert len(URL_F) == 23 and len(CONTENT_F) == 28, (len(URL_F), len(CONTENT_F))

def L(): return lgb.LGBMClassifier(random_state=SEED, n_jobs=2, verbose=-1)
def LR(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

# pre-build fold matrices once
cache = [prep.build(tr, [te]) for tr, te in folds]
Xd, (Xh,) = prep.build(dev, [hold])
yd, yh = y[dev], y[hold]

def run(cols, mk):
    idx = [F.index(c) for c in cols]
    cvf = []
    for (Xtr, (Xte,)), (tr, te) in zip(cache, folds):
        m = mk().fit(Xtr[:, idx], y[tr]); cvf.append(metrics(y[te], m.predict(Xte[:, idx]))["f1"])
    m = mk().fit(Xd[:, idx], yd); h = metrics(yh, m.predict(Xh[:, idx]))
    return dict(k=len(cols), cv_f1=float(np.mean(cvf)), cv_sd=float(np.std(cvf)), hold_f1=h["f1"], hold_recall=h["recall"], hold_fpr=h["fpr"] * 100, fp=h["fp"], fn=h["fn"])

R = {}
R["All features (LightGBM)"] = run(F, L)
R["URL features only"] = run(URL_F, L)
R["Content features only"] = run(CONTENT_F, L)
nos = [f for f in F if f not in ENGINEERED]
R["All minus 3 engineered scores"] = run(nos, L)
R["URL only minus 3 scores"] = run([f for f in URL_F if f not in ENGINEERED], L)
R["Only URLSimilarityIndex"] = run(["URLSimilarityIndex"], L)
R["Only LineOfCode"] = run(["LineOfCode"], L)
R["Only IsHTTPS"] = run(["IsHTTPS"], L)
R["All features (LogReg)"] = run(F, LR)
R["All minus 3 scores (LogReg)"] = run(nos, LR)
for k, v in R.items(): print(k, {a: round(b, 5) for a, b in v.items()}, flush=True)

# LightGBM gain ranking (dev, all features)
m = L().set_params(importance_type="gain").fit(Xd, yd)
gain = pd.Series(m.feature_importances_, index=F).sort_values(ascending=False)
gain.to_csv(f"{OUT}/lgbm_gain.csv", header=["gain"])
print(gain.head(10))

# cumulative removal of top-ranked features
cum = []
for k in range(0, 11):
    cols = [f for f in F if f not in gain.index[:k]]
    idx = [F.index(c) for c in cols]
    mm = L().fit(Xd[:, idx], yd); h = metrics(yh, mm.predict(Xh[:, idx]))
    cum.append(dict(k=k, removed=list(gain.index[:k]), f1=h["f1"], recall=h["recall"], fpr=h["fpr"] * 100, fp=h["fp"], fn=h["fn"]))
    print("remove", k, round(h["f1"], 5), round(h["recall"], 5), round(h["fpr"] * 100, 4), flush=True)
save("s3_ablation", dict(table=R, cumulative=cum, gain=gain.head(10).to_dict(), gain_share=(gain / gain.sum()).head(10).to_dict()))
