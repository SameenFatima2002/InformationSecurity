"""Compares YOUR results in out/ with the reference results in reference_out/ (the numbers used in the report)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
MINE, REF = os.path.join(HERE, "out"), os.path.join(HERE, "reference_out")
bad = []; n = 0

def load(folder, name):
    p = os.path.join(folder, name)
    return json.load(open(p)) if os.path.exists(p) else None

def close(a, b, tol): return abs(float(a) - float(b)) <= tol

def check(label, a, b, tol):
    global n; n += 1
    try: ok = close(a, b, tol)
    except Exception: ok = (a == b)
    if not ok: bad.append(f"{label}: yours={a}  report={b}")

def main():
    global bad, n; bad = []; n = 0
    if not os.path.isdir(MINE) or not os.path.exists(os.path.join(MINE, "tables.json")):
        print("No results in out/ yet - run the scripts first (python run_all.py)."); return 1
    # 1. data audit: counts must match exactly
    a, b = load(MINE, "s1_audit.json"), load(REF, "s1_audit.json")
    for k in ["n", "n_legit", "n_phish", "n_inputs", "missing", "dup_rows", "dup_urls", "dup_conflict", "n_binary", "n_continuous",
              "n_log", "n_tld", "tld_lt10", "tld_once", "dev_n", "hold_n", "n_sig", "n_eff05", "pca90", "pca95", "url_overlap_dev_hold"]:
        check("s1_audit." + k, a[k], b[k], 0)
    for k in ["com_share", "iqr_median", "iqr_max", "pc1", "dev_phish_pct"]: check("s1_audit." + k, a[k], b[k], 0.01)
    # 2. Table V (model comparison): ignore the last column (timing depends on your CPU)
    ta, tb = load(MINE, "tables.json"), load(REF, "tables.json")
    for ra, rb in zip(ta["tab5"], tb["tab5"]):
        for j in (1, 2, 3, 4): check(f"TableV {ra[0]} col{j}", ra[j], rb[j], 3e-4 if j != 3 else 0.02)
        if ra[5] != rb[5]:
            fa = [int(x) for x in ra[5].split("/")]; fb = [int(x) for x in rb[5].split("/")]
            for u, v in zip(fa, fb): check(f"TableV {ra[0]} FP/FN", u, v, 3)
    # 3. Tables VI-VIII: allow small drift (library versions)
    for t in ("tab6", "tab7", "tab8"):
        for ra, rb in zip(ta[t], tb[t]):
            for j in range(1, len(ra)):
                try: float(ra[j].replace(",", "")); num = True
                except Exception: num = False
                if num: check(f"{t} {ra[0]} col{j}", ra[j].replace(",", ""), rb[j].replace(",", ""), 0.03 if t == "tab8" else 0.005 if t == "tab6" else 0.001)
    # 4. SHAP shares
    sa, sb = load(MINE, "s6_shap.json"), load(REF, "s6_shap.json")
    for k in ["share_top1", "share_top3", "rho_shap_gain", "rho_shap_perm"]: check("s6_shap." + k, sa[k], sb[k], 0.05)
    # 5. step 8 (extra figures): confusion counts must agree with the hold-out FP/FN, AUC/AP, PCA counts
    ea, eb = load(MINE, "s8_extra.json"), load(REF, "s8_extra.json")
    if ea and eb:
        for k in ("pca90", "pca95"): check("s8." + k, ea[k], eb[k], 0)
        for k in ("corr_max_top12", "corr_mean_top12", "pc1"): check("s8." + k, ea[k], eb[k], 0.01)
        for m in ("NaiveBayes", "KNN", "LogReg", "LightGBM"):
            if isinstance(eb.get("cm", {}).get(m), list):
                for i in range(2):
                    for j in range(2): check(f"s8.cm {m}[{i}][{j}]", ea["cm"][m][i][j], eb["cm"][m][i][j], 3)
    print(f"Checked {n} values against the report/reference numbers.")
    if bad:
        print(f"{len(bad)} value(s) differ more than the allowed tolerance:"); [print("  -", x) for x in bad]
        print("\nSmall differences can come from a different Python/library version. Large ones usually mean a different dataset file or a skipped step.")
        return 1
    print("PASS - your results match the numbers in the corrected report (timing columns excluded).")
    return 0

if __name__ == "__main__": sys.exit(main())
