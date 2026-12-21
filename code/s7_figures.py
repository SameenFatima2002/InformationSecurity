import numpy as np, pandas as pd, json, glob
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
import shap
from common import OUT

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 260})
BLUE, RED, GREEN, PURPLE, ORANGE = "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"
J = lambda n: json.load(open(f"{OUT}/{n}.json"))

# ---------- Fig 2 ----------  (file names fig2..fig11 = figure numbers in the report; fig3, fig4, fig6, fig7 come from step 8)
eff = pd.read_csv(f"{OUT}/effect_sizes.csv").head(15)[::-1]
fig, ax = plt.subplots(figsize=(3.4, 3.01))
cols = ["#c0392b" if s > 0 else "#2471a3" for s in eff.signed]
ax.barh(eff.feature, eff.effect, color=cols)
ax.set_xlabel("Effect size (|rank-biserial r| or phi)"); ax.set_title("Top 15 features by univariate effect size")
ax.grid(axis="x", alpha=.25)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#c0392b", label="higher in phishing"), Patch(color="#2471a3", label="higher in legitimate")], loc="upper center", bbox_to_anchor=(.45, -.2), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2.png"); plt.close(fig)

# ---------- model results ----------
R = {}
for f in glob.glob(f"{OUT}/s2_*.json"):
    r = json.load(open(f)); R[r["name"]] = r
order = ["Majority class", "Logistic regression", "Decision tree", "Naive Bayes", "KNN (30k train)", "SVM-RBF (30k train)", "Random forest", "XGBoost",
         "LightGBM", "MLP", "Random forest (tuned)", "XGBoost (tuned)", "LightGBM (tuned)", "MLP (tuned)"]
tab5 = []
for n in order:
    r = R[n]; f1 = [c["f1"] for c in r["cv"]]; fpr = [c["fpr"] for c in r["cv"]]; h = r["hold"]
    tab5.append([n, f"{np.mean(f1):.5f}", f"{np.std(f1):.5f}", f"{np.mean(fpr)*100:.2f}", f"{h['f1']:.5f}", f"{h['fp']} / {h['fn']}", f"{h['ms_per_1k']:.1f}"])
nine = order[1:10]
short = ["LogReg", "DecisionTree", "NaiveBayes", "KNN", "SVM", "RandomForest", "XGBoost", "LightGBM", "MLP"]
err = [1 - np.mean([c["f1"] for c in R[n]["cv"]]) for n in nine]
sd = [np.std([c["f1"] for c in R[n]["cv"]]) for n in nine]
tm = [R[n]["hold"]["ms_per_1k"] for n in nine]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 3.4), sharex=True)
floor = 1e-6; x = np.arange(9)
vals = [max(e, floor) for e in err]
a1.bar(x, vals, color=BLUE, yerr=[[min(s, v - floor * 0.5) if v > floor else 0 for s, v in zip(sd, vals)], sd], capsize=2, error_kw=dict(lw=.9))
a1.set_yscale("log"); a1.set_ylim(floor, 1e-2); a1.set_ylabel("CV error = 1 − F1 (log)")
for xi, e in zip(x, err):
    if e < 1e-6: a1.text(xi, 1.6e-6, "0", ha="center", fontsize=6)
a1.set_title("Model comparison (5-fold CV, phishing = positive)")
a2.bar(x, [max(t, 0.05) for t in tm], color=ORANGE); a2.set_yscale("log"); a2.set_ylabel("Predict time (ms / 1k URLs)")
a2.set_xticks(x); a2.set_xticklabels(short, rotation=40, ha="right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig5.png"); plt.close(fig)

# paired Wilcoxon over folds
def folds(n): return np.array([c["f1"] for c in R[n]["cv"]])
wil = {}
for other in ["XGBoost", "Random forest", "MLP"]:
    d = folds("LightGBM") - folds(other)
    wil[other] = 1.0 if np.all(d == 0) else float(wilcoxon(folds("LightGBM"), folds(other), zero_method="wilcox").pvalue)

# ---------- ablation ----------
A = J("s3_ablation"); T = A["table"]
tab6 = [[n, str(v["k"]), f"{v['cv_f1']:.5f}", f"{v['hold_recall']:.5f}", f"{v['hold_fpr']:.2f}"] for n, v in T.items()]
cum = A["cumulative"]
fig, ax = plt.subplots(figsize=(3.4, 2.72)); ax2 = ax.twinx()
k = [c["k"] for c in cum]
l1, = ax.plot(k, [c["f1"] for c in cum], "-o", color=BLUE, ms=3, lw=1.3, label="F1")
l2, = ax.plot(k, [c["recall"] for c in cum], "--s", color=RED, ms=3, lw=1.3, label="Recall")
l3, = ax2.plot(k, [c["fpr"] for c in cum], ":^", color=GREEN, ms=3, lw=1.5, label="FPR (%)")
ax.set_xlabel("Number of top-ranked features removed"); ax.set_ylabel("Hold-out score"); ax2.set_ylabel("FPR (%)")
ax2.spines["right"].set_visible(True); ax.grid(alpha=.25); ax.set_title("Removing the top-ranked features (LightGBM)")
ax.legend(handles=[l1, l2, l3], loc="upper center", bbox_to_anchor=(.5, -.25), ncol=3, frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig8.png"); plt.close(fig)

# ---------- TLD ----------
T4 = J("s4_tld")["rows"]
tab7 = [[r["group"], f"{r['pages']:,}", f"{r['phish_pct']:.1f}", f"{r['seen_f1']:.5f}", f"{r['unseen_f1']:.5f}", f"{r['unseen_notld_f1']:.5f}"] for r in T4]
fig, ax = plt.subplots(figsize=(3.4, 2.62)); x = np.arange(len(T4)); w = .27
ax.bar(x - w, [r["seen_f1"] for r in T4], w, color=BLUE, label="Seen TLD (random split)")
ax.bar(x, [r["unseen_f1"] for r in T4], w, color=RED, label="Unseen TLD, all features")
ax.bar(x + w, [r["unseen_notld_f1"] for r in T4], w, color=GREEN, label="Unseen TLD, TLD features removed")
lab = [r["group"] if r["group"].startswith(".") else "rare\n(pooled)" for r in T4]
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0.999, 1.0003); ax.set_ylabel("F1 (phishing)"); ax.grid(axis="y", alpha=.25)
ax.set_title("Leave-one-TLD-out generalisation (LightGBM)")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), frameon=False, ncol=1)
fig.tight_layout(); fig.savefig(f"{OUT}/fig9.png"); plt.close(fig)

# ---------- robustness ----------
Rb = J("s5_robust"); mods = ["LightGBM", "Random forest", "Logistic regression", "MLP"]
tab8 = []
for m in mods:
    nz = Rb["noise"][m]; ev = Rb["evasion"][m]; ec = Rb["evasion_content"][m]
    tab8.append([m, f"{nz['L0']['f1']:.4f}", f"{nz['L3']['f1']:.4f}", f"{nz['L5']['f1']:.4f}", f"{ev['3']:.4f}", f"{ev['5']:.4f}", f"{ec['5']:.4f}"])
colr = {"LightGBM": BLUE, "Random forest": RED, "Logistic regression": GREEN, "MLP": PURPLE}
nm = {"LightGBM": "LightGBM", "Random forest": "RandomForest", "Logistic regression": "LogReg", "MLP": "MLP"}
fig, (a, b) = plt.subplots(2, 1, figsize=(3.3, 3.77))
for m in mods:
    a.plot(range(6), [Rb["noise"][m][f"L{i}"]["f1"] for i in range(6)], "-o", ms=3, color=colr[m], label=nm[m])
    b.plot(range(6), [Rb["evasion"][m][str(i)] for i in range(6)], "-o", ms=3, color=colr[m], label=nm[m])
a.set_xticks(range(6)); a.set_xticklabels([f"L{i}" for i in range(6)]); a.set_ylabel("F1"); a.grid(alpha=.25)
a.set_xlabel("Noise level (L0 = clean; L5: σ=2 std, 20% flips)"); a.set_title("(a) Random feature noise")
a.legend(ncol=2, frameon=False, loc="lower left")
b.set_ylabel("Recall"); b.grid(alpha=.25); b.set_xlabel("Top-k features set to legitimate-like values (phishing rows only)")
b.set_title("(b) Targeted evasion of the most important features")
fig.tight_layout(); fig.savefig(f"{OUT}/fig10.png"); plt.close(fig)

# ---------- SHAP ----------
sv = np.load(f"{OUT}/shap_values.npy"); X = pd.read_csv(f"{OUT}/shap_X.csv")
plt.figure(figsize=(3.4, 3.1))
shap.summary_plot(sv, X, max_display=12, show=False, plot_size=None)
ax = plt.gca(); ax.set_xlabel("SHAP value (positive = pushes towards phishing)", fontsize=7); ax.set_title("SHAP summary, LightGBM, 5,000 hold-out pages", fontsize=7.5)
ax.tick_params(labelsize=6.5)
for a in plt.gcf().axes[1:]: a.tick_params(labelsize=5); a.yaxis.label.set_size(6)
plt.tight_layout(); plt.savefig(f"{OUT}/fig11.png"); plt.close()

json.dump(dict(tab5=tab5, tab6=tab6, tab7=tab7, tab8=tab8, wilcoxon=wil), open(f"{OUT}/tables.json", "w"), indent=1)
print(json.dumps(dict(tab5=tab5, tab6=tab6, tab7=tab7, tab8=tab8, wilcoxon=wil), indent=0))
