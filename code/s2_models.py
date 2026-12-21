# Report mapping: Algorithm 2 (train/tune/evaluate), Eqs. 12-27
import time, sys, os, pickle
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import ParameterSampler, StratifiedKFold, cross_val_score
import xgboost as xgb, lightgbm as lgb
from common import *

df = load(); prep = Prep(df); dev, hold, folds = get_splits(df); y = prep.y
SUBN = 30000

def mk(name, p=None):
    p = p or {}
    if name == "Majority class": return DummyClassifier(strategy="most_frequent")
    if name == "Logistic regression": return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    if name == "Decision tree": return DecisionTreeClassifier(random_state=SEED)
    if name == "Naive Bayes": return GaussianNB()
    if name == "KNN (30k train)": return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=2))
    if name == "SVM-RBF (30k train)": return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0))
    if name.startswith("Random forest"): return RandomForestClassifier(n_estimators=p.get("n_estimators", 100), max_depth=p.get("max_depth"), min_samples_leaf=p.get("min_samples_leaf", 1), max_features=p.get("max_features", "sqrt"), n_jobs=2, random_state=SEED)
    if name.startswith("XGBoost"): return xgb.XGBClassifier(n_estimators=p.get("n_estimators", 100), max_depth=p.get("max_depth", 6), learning_rate=p.get("learning_rate", 0.3), subsample=p.get("subsample", 1.0), colsample_bytree=p.get("colsample_bytree", 1.0), n_jobs=2, random_state=SEED, tree_method="hist", verbosity=0)
    if name.startswith("LightGBM"): return lgb.LGBMClassifier(n_estimators=p.get("n_estimators", 100), num_leaves=p.get("num_leaves", 31), learning_rate=p.get("learning_rate", 0.1), subsample=p.get("subsample", 1.0), subsample_freq=1 if p.get("subsample", 1.0) < 1 else 0, colsample_bytree=p.get("colsample_bytree", 1.0), n_jobs=2, random_state=SEED, verbose=-1)
    if name.startswith("MLP"): return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=p.get("hidden_layer_sizes", (64, 32)), alpha=p.get("alpha", 1e-4), learning_rate_init=p.get("learning_rate_init", 1e-3), early_stopping=True, max_iter=200, random_state=SEED))
    raise ValueError(name)

SPACE = {
 "Random forest": dict(n_estimators=[100, 200, 300], max_depth=[None, 20, 40], min_samples_leaf=[1, 2, 4], max_features=["sqrt", 0.3, 0.5]),
 "XGBoost": dict(n_estimators=[100, 200, 300], max_depth=[4, 6, 8], learning_rate=[0.05, 0.1, 0.3], subsample=[0.7, 0.85, 1.0], colsample_bytree=[0.6, 0.8, 1.0]),
 "LightGBM": dict(n_estimators=[100, 200, 300], num_leaves=[15, 31, 63], learning_rate=[0.05, 0.1, 0.2], subsample=[0.7, 0.85, 1.0], colsample_bytree=[0.6, 0.8, 1.0]),
 "MLP": dict(hidden_layer_sizes=[(32,), (64, 32), (128, 64), (64, 64, 32)], alpha=[1e-5, 1e-4, 1e-3], learning_rate_init=[1e-3, 3e-3, 1e-2]),
}

def fit_predict(name, p, tr, te_list):
    """fit on rows tr, return list of (pred, score, predict_seconds) for each te."""
    Xtr, Xte = prep.build(tr, te_list)
    ytr = y[tr]
    if "30k" in name:
        s = np.random.RandomState(SEED).choice(len(tr), SUBN, replace=False)
        Xtr, ytr = Xtr[s], ytr[s]
    m = mk(name, p).fit(Xtr, ytr)
    res = []
    for X in Xte:
        t = time.perf_counter(); pred = m.predict(X); dt = time.perf_counter() - t
        if hasattr(m, "predict_proba"): sc = m.predict_proba(X)[:, 1]
        elif hasattr(m, "decision_function"): sc = m.decision_function(X)
        else: sc = pred
        res.append((pred, sc, dt))
    return res

def tune(base):
    rs = np.random.RandomState(SEED)
    sub = rs.choice(dev, 40000, replace=False)
    Xs, _ = prep.build(sub, [])
    n = 4 if base == "MLP" else 6
    best = (-1, None)
    for p in ParameterSampler(SPACE[base], n_iter=n, random_state=SEED):
        sc = cross_val_score(mk(base, p), Xs, y[sub], cv=StratifiedKFold(3, shuffle=True, random_state=SEED), scoring="f1").mean()
        print("  tune", base, p, round(sc, 5), flush=True)
        if sc > best[0]: best = (sc, p)
    return best[1], best[0]

NAMES = ["Majority class", "Logistic regression", "Decision tree", "Naive Bayes", "KNN (30k train)", "SVM-RBF (30k train)",
         "Random forest", "XGBoost", "LightGBM", "MLP"]
TUNED = ["Random forest", "XGBoost", "LightGBM", "MLP"]
only = sys.argv[1:]  # optional subset

def run(name, p):
    fn = f"{OUT}/s2_{name.replace(' ', '_').replace('(', '').replace(')', '')}.json"
    if os.path.exists(fn): print("skip", name); return
    t0 = time.time()
    cv = []
    for k, (tr, te) in enumerate(folds):
        pred, sc, _ = fit_predict(name, p, tr, [te])[0]
        cv.append(metrics(y[te], pred, sc))
    pred, sc, dt = fit_predict(name, p, dev, [hold])[0]
    ho = metrics(y[hold], pred, sc); ho["ms_per_1k"] = dt / len(hold) * 1000 * 1000
    r = dict(name=name, params=p, cv=cv, hold=ho)
    json.dump(r, open(fn, "w"), indent=1, default=float)
    print(f"{name}: cvF1={np.mean([c['f1'] for c in cv]):.5f} holdF1={ho['f1']:.5f} FP/FN={ho['fp']}/{ho['fn']} ms/1k={ho['ms_per_1k']:.1f} [{time.time()-t0:.0f}s]", flush=True)

for n in NAMES:
    if only and n not in only: continue
    run(n, None)
tp = {}
for b in TUNED:
    n = b + " (tuned)"
    if only and n not in only: continue
    p, s = tune(b); tp[b] = (p, s)
    run(n, p)
