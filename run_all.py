"""One-command runner for the whole PhiUSIIL experiment (works on Windows, macOS, Linux).

Usage (from inside this folder):
    python run_all.py              # run everything, then check results
    python run_all.py --fresh      # delete old model results first (needed to re-run step 2)
    python run_all.py --from s3    # continue from step 3 (s3_ablation) onwards
    python run_all.py --only s6    # run just one step
    python run_all.py --check      # only compare your out/ with reference_out/
"""
import os, sys, time, glob, subprocess, importlib

HERE = os.path.dirname(os.path.abspath(__file__))
CODE, OUT = os.path.join(HERE, "code"), os.path.join(HERE, "out")
DATA = os.path.join(HERE, "data", "PhiUSIIL_Phishing_URL_Dataset.csv")
STEPS = ["s1_audit_features", "s2_models", "s3_ablation", "s4_tld", "s5_robust", "s6_shap", "s7_figures", "s8_extra_figures"]
NOTE = {"s1_audit_features": "data audit, effect sizes, MI/RF, PCA        (~1-3 min)",
        "s2_models": "9 models + 4 tuned, CV + hold-out          (slowest, ~8-30 min)",
        "s3_ablation": "feature-group ablation                    (~2-5 min)",
        "s4_tld": "leave-one-TLD-out                          (~1-3 min)",
        "s5_robust": "noise + evasion tests                     (~1-3 min)",
        "s6_shap": "SHAP + permutation importance             (~1-3 min)",
        "s7_figures": "figures + tables.json                     (<1 min)",
        "s8_extra_figures": "extra figures 3,4,6,7 (hist, corr/PCA, ROC/PR, confusion)  (~2-6 min)"}

def preflight():
    ok = True
    if sys.version_info < (3, 10):
        print("Python 3.10 or newer is needed (3.11/3.12/3.13 recommended)."); ok = False
    for mod in ["numpy", "pandas", "scipy", "sklearn", "xgboost", "lightgbm", "shap", "matplotlib"]:
        try: importlib.import_module(mod)
        except Exception as e:
            print(f"Missing package: {mod}  ->  pip install -r requirements.txt"); ok = False
    if not os.path.exists(DATA):
        print(f"Dataset not found. Put PhiUSIIL_Phishing_URL_Dataset.csv here:\n  {DATA}"); ok = False
    return ok

def run_step(name):
    os.makedirs(OUT, exist_ok=True)
    log = os.path.join(OUT, name.split("_")[0] + "_" + "_".join(name.split("_")[1:]) + ".log")
    print(f"\n=== {name}: {NOTE[name]}", flush=True)
    t = time.time()
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run([sys.executable, name + ".py"], cwd=CODE, stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t
    if r.returncode != 0:
        print(f"FAILED after {dt:.0f}s. Last lines of {log}:")
        print("".join(open(log, encoding="utf-8", errors="replace").readlines()[-15:])); sys.exit(1)
    print(f"done in {dt:.0f}s  (log: {os.path.relpath(log, HERE)})", flush=True)

def main():
    a = sys.argv[1:]
    if "--check" in a:
        import check_results; sys.exit(check_results.main())
    if not preflight(): sys.exit(1)
    steps = STEPS
    if "--only" in a:
        key = a[a.index("--only") + 1]; steps = [s for s in STEPS if s.startswith(key)]
    elif "--from" in a:
        key = a[a.index("--from") + 1]; i = [k for k, s in enumerate(STEPS) if s.startswith(key)][0]; steps = STEPS[i:]
    if not steps: print("unknown step"); sys.exit(1)
    if "--fresh" in a:
        for f in glob.glob(os.path.join(OUT, "s2_*.json")): os.remove(f)   # step 2 skips models that already have a result file
    t0 = time.time()
    for s in steps: run_step(s)
    print(f"\nAll steps finished in {(time.time()-t0)/60:.1f} min.")
    if len(steps) == len(STEPS):
        import check_results; check_results.main()

if __name__ == "__main__":
    sys.path.insert(0, HERE); main()
