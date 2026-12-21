# Report mapping: Algorithm 4 (leave-one-TLD-out)
import numpy as np, pandas as pd
import lightgbm as lgb
from common import *

df = load(); prep = Prep(df); dev, hold, folds = get_splits(df); y = prep.y
F = prep.features
def L(): return lgb.LGBMClassifier(random_state=SEED, n_jobs=2, verbose=-1)

tld = df.TLD.astype(str).values
vc = df.TLD.value_counts()
top8 = list(vc.index[:8])
rare = set(vc[vc < 500].index)
groups = {f".{t}": np.where(tld == t)[0] for t in top8}
groups["Rare TLDs (<500 pages)"] = np.where(np.isin(tld, list(rare)))[0]

# regular model (trained on dev) -> "seen" score on the hold-out part of each group
Xd, (Xh,) = prep.build(dev, [hold])
m0 = L().fit(Xd, y[dev]); ph = m0.predict(Xh)
hold_pos = {h: i for i, h in enumerate(hold)}
no_tld_idx = [i for i, f in enumerate(F) if f not in TLD_FEATS]

rows = []
for name, gi in groups.items():
    tr = np.setdiff1d(np.arange(len(df)), gi)
    Xtr, (Xte,) = prep.build(tr, [gi])
    a = metrics(y[gi], L().fit(Xtr, y[tr]).predict(Xte))
    b = metrics(y[gi], L().fit(Xtr[:, no_tld_idx], y[tr]).predict(Xte[:, no_tld_idx]))
    hi = np.array([hold_pos[i] for i in gi if i in hold_pos])
    seen = metrics(y[hold][hi], ph[hi])["f1"]
    rows.append(dict(group=name, pages=int(len(gi)), phish_pct=float(y[gi].mean() * 100), seen_f1=seen,
                     unseen_f1=a["f1"], unseen_fp=a["fp"], unseen_fn=a["fn"], unseen_notld_f1=b["f1"], notld_fp=b["fp"], notld_fn=b["fn"]))
    print(rows[-1], flush=True)
save("s4_tld", dict(rows=rows, n_rare_tlds=len(rare)))
