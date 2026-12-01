"""Generate the numerical tables of the paper (LaTeX rows) and the paired tests
quoted in the text directly from the CSV files in results/.

Usage: python scripts/make_tables.py > results/tables.tex
"""
import glob

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R = "results"
ORDER = ["MOBD (proposed)", "w/o chaos penalty (kappa=0)", "uniform random weights (randomized lasso)", "w/o MOVE",
         "w/o GAT", "w/o interaction terms", "Lasso-LR", "ElasticNet-LR", "Random forest", "SVM (RBF)", "MLP", "MOGONET"]
LAB = {"w/o chaos penalty (kappa=0)": r"\quad w/o chaos penalty ($\kappa=0$)",
       "uniform random weights (randomized lasso)": r"\quad uniform random weights",
       "w/o MOVE": r"\quad w/o MOVE", "w/o GAT": r"\quad w/o GAT", "w/o interaction terms": r"\quad w/o interactions",
       "MOGONET": r"MOGONET"}


def pm(x, d=3):
    return f"${x.mean():.{d}f}\\pm{x.std():.{d}f}$"


def paired(df, a, b, col="AUC", key="rep"):
    x = df[df.method == a].sort_values(key)[col].values
    y = df[df.method == b].sort_values(key)[col].values
    return (x - y).mean(), wilcoxon(x, y).pvalue


sim = pd.read_csv(f"{R}/simulation.csv")
print("% ---- Table: simulation")
for m in ORDER:
    d = sim[sim.method == m]
    sel = (f"{pm(d.main_TPR, 2)} & {pm(d.main_FDP, 3)}" if d.main_TPR.notna().any() else "--- & ---")
    print(f"{LAB.get(m, m)} & {pm(d.AUC)} & {pm(d.F1)} & {sel}\\\\")
print("% paired AUC tests vs MOBD (simulation)")
for m in ORDER[1:]:
    print(f"% {m}: diff={paired(sim, ORDER[0], m)[0]:+.3f}, p={paired(sim, ORDER[0], m)[1]:.2g}")
p = sim[sim.method == ORDER[0]]
print(f"% interactions: AP attention {pm(p.AP_attention_only)} diffcorr {pm(p.AP_diffcorr_only)} final {pm(p.int_AP)}"
      f" n_sel {p.int_n_sel.mean():.2f} precision {p.int_precision.mean():.3f} TPR {p.int_TPR.mean():.3f}"
      f" true pairs in graph {p.graph_pairs_true.mean():.2f} in candidates {p.int_in_candidates.mean():.2f}")

st = pd.read_csv(f"{R}/stability.csv")
print("% stability:", st.groupby("variant")[["jaccard", "TPR", "FDP"]].mean().round(3).to_dict())

sens = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/sens_*.csv"))])
print("% sensitivity (AUC, int_AP):")
print("% " + sens.groupby(["param", "value"])[["AUC", "int_AP"]].mean().round(3).to_string().replace("\n", "\n% "))

cv = pd.read_csv(f"{R}/rosmap_cv_all.csv")
sp = pd.read_csv(f"{R}/rosmap_split.csv")
print("% ---- Table: ROSMAP")
for m in ORDER:
    d = cv[cv.method == m]
    print(f"{LAB.get(m, m)} & {pm(d.AUC)} & {pm(d.F1)} & {sp[sp.method == m].AUC.values[0]:.3f}\\\\")
for m in ORDER[1:]:
    dlt, pv = paired(cv, ORDER[0], m, key="fold")
    print(f"% ROSMAP {m}: diff={dlt:+.3f}, p={pv:.2g}")

feat = pd.read_csv(f"{R}/rosmap_full_features.csv").head(15)
print("% ---- Table: ROSMAP top-15 (feature, coef, sel_freq, p, q)")
print("% " + feat.round(5).to_string().replace("\n", "\n% "))
cvf = pd.read_csv(f"{R}/rosmap_cv_features_all.csv")
for f in ["hsa-miR-132", "hsa-miR-129-5p"]:
    ranks = [list(cvf[cvf.fold == k].feature).index(f) + 1 for k in sorted(cvf.fold.unique())]
    print(f"% rank of {f} across CV folds: {ranks} (median {np.median(ranks)})")
