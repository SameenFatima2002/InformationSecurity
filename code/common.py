# Report mapping: see docs/REPORT_TO_FILE_MAP.md (Algorithm 1 and Eqs. 1-5: data preparation and split; Eqs. 6-11: feature analysis in s1).
"""Shared data loading / splitting / metrics for the PhiUSIIL evaluation (seed 42)."""
import numpy as np, pandas as pd, json, os, warnings
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (f1_score, precision_score, recall_score, accuracy_score,
                             matthews_corrcoef, roc_auc_score, average_precision_score, confusion_matrix)
warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CSV = f"{ROOT}/data/PhiUSIIL_Phishing_URL_Dataset.csv"
OUT = f"{ROOT}/out"
SEED = 42
os.makedirs(OUT, exist_ok=True)  # make sure the output folder exists (added for laptop use)
DROP = ["FILENAME", "URL", "Domain", "Title"]
TLD_FEATS = ["TLDLegitimateProb", "TLDFreq", "TLDLength"]
ENGINEERED = ["URLSimilarityIndex", "TLDLegitimateProb", "URLCharProb"]


def load():
    df = pd.read_csv(CSV)
    df["y"] = (df["label"] == 0).astype(int)  # 1 = phishing (positive class)
    return df


def numeric_cols(df):
    return [c for c in df.columns if c not in DROP + ["TLD", "label", "y"]]


def is_binary(s):
    return set(pd.unique(s)).issubset({0, 1})


def log_cols(df):
    """count-type (integer, non-binary, non-negative) features with skewness > 2 get log1p."""
    cols = []
    for c in numeric_cols(df):
        s = df[c]
        if pd.api.types.is_integer_dtype(s) and not is_binary(s) and s.min() >= 0 and s.skew() > 2:
            cols.append(c)
    return cols


def get_splits(df):
    """20% group-aware stratified hold-out (groups = URL), then 5 group-stratified CV folds on dev."""
    groups = df["URL"].values
    y = df["y"].values
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    dev_idx, hold_idx = next(outer.split(df, y, groups))
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = [(dev_idx[a], dev_idx[b]) for a, b in inner.split(dev_idx, y[dev_idx], groups[dev_idx])]
    return dev_idx, hold_idx, folds


class Prep:
    """Deterministic log1p on skewed counts + TLD frequency encoding fitted on the training rows only."""
    def __init__(self, df):
        self.df = df
        self.num = numeric_cols(df)
        self.logc = log_cols(df)
        self.features = self.num + ["TLDFreq"]
        # TLDFreq is a feature produced by us (the original column set has no TLDFreq); keep names unique
        self.Xnum = df[self.num].astype(float).copy()
        for c in self.logc:
            self.Xnum[c] = np.log1p(self.Xnum[c])
        self.Xnum = self.Xnum.values
        self.tld = df["TLD"].astype(str).values
        self.y = df["y"].values

    def build(self, train_idx, test_idx_list):
        freq = pd.Series(self.tld[train_idx]).value_counts(normalize=True)
        def enc(idx):
            f = pd.Series(self.tld[idx]).map(freq).fillna(0.0).values
            return np.column_stack([self.Xnum[idx], f])
        return enc(train_idx), [enc(i) for i in test_idx_list]


def metrics(y, pred, score=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = dict(f1=f1_score(y, pred, zero_division=0), precision=precision_score(y, pred, zero_division=0),
             recall=recall_score(y, pred, zero_division=0), accuracy=accuracy_score(y, pred),
             mcc=matthews_corrcoef(y, pred), fpr=fp / max(fp + tn, 1), fp=int(fp), fn=int(fn))
    if score is not None and len(set(y)) > 1:
        m["roc_auc"] = roc_auc_score(y, score)
        m["pr_auc"] = average_precision_score(y, score)
    return m


def save(name, obj):
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump(obj, f, indent=1, default=float)
