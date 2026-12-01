"""Figures 2-7 from the CSV files in results/."""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R, F = "results", "figures"
os.makedirs(F, exist_ok=True)
INK, SUB, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
OMICS_COL = {"mRNA": BLUE, "methylation": ORANGE, "miRNA": AQUA}
plt.rcParams.update({"font.size": 7, "axes.edgecolor": SUB, "axes.labelcolor": INK, "xtick.color": SUB,
                     "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white"})
PROPOSED = ["MOBD (proposed)", "w/o chaos penalty (kappa=0)", "uniform random weights (randomized lasso)",
            "w/o MOVE", "w/o GAT", "w/o interaction terms"]
BASE = ["Lasso-LR", "ElasticNet-LR", "Random forest", "SVM (RBF)", "MLP", "MOGONET"]
SHORT = {"w/o chaos penalty (kappa=0)": "w/o chaos (κ=0)", "uniform random weights (randomized lasso)": "uniform weights",
         "w/o interaction terms": "w/o interactions"}


def hbox(ax, df, col, order, xlabel):
    data = [df.loc[df.method == m, col].dropna().values for m in order]
    ypos = np.arange(len(order))[::-1]
    for y, v, m in zip(ypos, data, order):
        c = BLUE if m in PROPOSED else GRAY
        ax.boxplot(v, positions=[y], orientation="horizontal", widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=c + "33", edgecolor=c, lw=0.8), medianprops=dict(color=c, lw=1.5),
                   whiskerprops=dict(color=c, lw=0.8), capprops=dict(color=c, lw=0.8))
        ax.scatter(v, y + np.random.default_rng(0).uniform(-0.15, 0.15, len(v)), s=4, color=c, alpha=0.6, lw=0)
    ax.set_yticks(ypos)
    ax.set_yticklabels([SHORT.get(m, m) for m in order])
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


# ---------------------------------------------------------------- Fig 2: simulation prediction + selection
sim = pd.read_csv(f"{R}/simulation.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1]))
hbox(axs[0], sim, "AUC", PROPOSED + BASE, "Test AUC (20 replicates)")
axs[0].set_title("(a) Prediction", loc="left", fontsize=8, color=INK)
sel_methods = ["MOBD (proposed)", "w/o chaos penalty (kappa=0)", "uniform random weights (randomized lasso)",
               "Lasso-LR", "ElasticNet-LR"]
g = sim[sim.method.isin(sel_methods)].groupby("method")[["main_TPR", "main_FDP"]].agg(["mean", "std"]).reindex(sel_methods)
y = np.arange(len(sel_methods))[::-1]
axs[1].barh(y + 0.18, g[("main_TPR", "mean")], 0.34, xerr=g[("main_TPR", "std")], color=BLUE, label="TPR",
            error_kw=dict(lw=0.6, ecolor=SUB))
axs[1].barh(y - 0.18, g[("main_FDP", "mean")], 0.34, xerr=g[("main_FDP", "std")], color=ORANGE, label="FDP",
            error_kw=dict(lw=0.6, ecolor=SUB))
axs[1].axvline(0.05, color=INK, lw=0.7, ls="--")
axs[1].text(0.06, y[0] + 0.55, "target FDR 0.05", fontsize=6, color=INK)
axs[1].set_yticks(y)
axs[1].set_yticklabels([SHORT.get(m, m) for m in sel_methods])
axs[1].set_xlim(0, 1.05)
axs[1].set_xlabel("Main-effect selection (mean ± SD)")
axs[1].legend(frameon=False, loc="upper right")
axs[1].grid(axis="y", visible=False)
axs[1].set_title("(b) Feature selection vs. ground truth", loc="left", fontsize=8, color=INK)
plt.tight_layout()
plt.savefig(f"{F}/Fig2.png")
plt.close()

# ---------------------------------------------------------------- Fig 3: interaction recovery
p = sim[sim.method == "MOBD (proposed)"]
nog = sim[sim.method == "w/o GAT"]
cols = [("GAT attention only", p["AP_attention_only"]), ("Differential correlation only", p["AP_diffcorr_only"]),
        ("MOBD q-value ranking", p["int_AP"]), ("MOBD w/o GAT", nog["int_AP"])]
fig, ax = plt.subplots(figsize=(3.5, 2.4))
for k, (lab, v) in enumerate(cols):
    c = ORANGE if k == 0 else BLUE
    ax.boxplot(v.dropna(), positions=[k], widths=0.5, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor=c + "33", edgecolor=c, lw=0.8), medianprops=dict(color=c, lw=1.5),
               whiskerprops=dict(color=c, lw=0.8), capprops=dict(color=c, lw=0.8))
    ax.scatter(k + np.random.default_rng(1).uniform(-0.12, 0.12, len(v)), v, s=5, color=c, alpha=0.6, lw=0)
ax.set_xticks(range(4))
ax.set_xticklabels([c[0] for c in cols], rotation=20, ha="right")
ax.set_ylabel("Average precision vs. true interactions")
ax.set_ylim(-0.02, 1.02)
ax.grid(axis="x", visible=False)
plt.savefig(f"{F}/Fig3.png")
plt.close()

# ---------------------------------------------------------------- Fig 4: sensitivity
sens = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/sens_*.csv"))])
default = sens[sens.param == "default"]
dflt = {"latent": 16, "beta_kl": 1.5, "lambda_cross": 0.1, "att_keep_quantile": 0.0, "n_interactions": 50,
        "kappa": 0.5, "chaos_r": 4.0, "B": 20, "k_neighbors": 8, "heads": 4}
label = {"latent": "latent\ndim ℓ", "beta_kl": "β_KL", "lambda_cross": "λ_cross", "att_keep_quantile": "attention\npruning q",
         "n_interactions": "candidate\npairs T", "kappa": "chaos\nstrength κ", "chaos_r": "logistic-\nmap r",
         "B": "chaos\nrounds B", "k_neighbors": "graph\nk-NN", "heads": "GAT\nheads K"}
params = list(dflt)
fig, axs = plt.subplots(2, len(params), figsize=(7.2, 2.9), sharey="row")
for j, prm in enumerate(params):
    sub = pd.concat([sens[sens.param == prm], default.assign(value=dflt[prm])])
    sub["value"] = sub["value"].astype(float)
    for i, met in enumerate(["AUC", "int_AP"]):
        g = sub.groupby("value")[met].agg(["mean", "std"]).sort_index()
        ax = axs[i, j]
        ax.errorbar(range(len(g)), g["mean"], yerr=g["std"], color=BLUE, lw=1.2, marker="o", ms=3, capsize=1.5,
                    elinewidth=0.6)
        k = list(g.index).index(float(dflt[prm]))
        ax.plot(k, g["mean"].iloc[k], "o", ms=5, mfc="white", mec=ORANGE, mew=1.2)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([f"{v:g}" for v in g.index], fontsize=5.5, rotation=45 if len(g) > 3 else 0)
        ax.set_xlim(-0.5, len(g) - 0.5)
        if i == 1:
            ax.set_xlabel(label[prm], fontsize=6)
        if j == 0:
            ax.set_ylabel("Test AUC" if met == "AUC" else "Interaction AP")
axs[0, 0].set_ylim(0.6, 0.95)
axs[1, 0].set_ylim(0, 1)
plt.tight_layout(w_pad=0.3)
plt.savefig(f"{F}/Fig4.png")
plt.close()

# ---------------------------------------------------------------- Fig 5: ROSMAP CV
cvf = [f"{R}/rosmap_cv_all.csv"]
if cvf:
    cv = pd.concat([pd.read_csv(f) for f in cvf])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    hbox(axs[0], cv, "AUC", PROPOSED + BASE, "AUC (5-fold CV × 2 repeats)")
    hbox(axs[1], cv, "F1", PROPOSED + BASE, "F1 (5-fold CV × 2 repeats)")
    axs[1].tick_params(labelleft=False)
    plt.tight_layout()
    plt.savefig(f"{F}/Fig5.png")
    plt.close()

# ---------------------------------------------------------------- Fig 6: ROSMAP top features
ann = {"ENSG00000168743": "NPNT", "ENSG00000242349": "NPPA-AS1", "ENSG00000267488": "AC131056.3",
       "ENSG00000182310": "SPACA6", "ENSG00000204219": "TCEA3", "ENSG00000235501": "CNN3-DT",
       "ENSG00000142765": "SYTL1", "ENSG00000180777": "ANKRD30B", "ENSG00000125534": "PPDPF",
       "ENSG00000155980": "KIF5A", "ENSG00000105419": "MEIS3"}


def omic(f):
    if "*" in f:
        return "interaction"
    return "mRNA" if f.startswith("ENSG") else ("methylation" if f.startswith("cg") else "miRNA")


def nice(f):
    return "×".join(ann.get(x.split(".")[0], x).replace("hsa-", "") for x in f.split("*"))


full = pd.read_csv(f"{R}/rosmap_full_features.csv").head(20)
fig, ax = plt.subplots(figsize=(3.5, 3.6))
yy = np.arange(len(full))[::-1]
cols = [OMICS_COL.get(omic(f), GRAY) for f in full.feature]
ax.barh(yy, -np.log10(full.p), color=cols, height=0.7)
for y_, (f, c) in zip(yy, zip(full.feature, full.coef)):
    pass
ax.set_yticks(yy)
ax.set_yticklabels([nice(f) + ("  (↓AD)" if c < 0 else "  (↑AD)") for f, c in zip(full.feature, full.coef)], fontsize=6)
ax.axvline(-np.log10(full.p[full.q < 0.05].max()) if (full.q < 0.05).any() else 99, color=INK, lw=0.6, ls="--")
ax.set_xlabel("−log10 permutation p-value")
ax.grid(axis="y", visible=False)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=v, label=k) for k, v in OMICS_COL.items()] + [Patch(color=GRAY, label="interaction")],
          frameon=False, fontsize=6, loc="lower right", bbox_to_anchor=(0.9, 0.0))
plt.savefig(f"{F}/Fig6.png")
plt.close()

# ---------------------------------------------------------------- Fig 7: ROSMAP latent space
lat = pd.read_csv(f"{R}/rosmap_full_latent.csv")
Z = lat.drop(columns="label").values
Z = (Z - Z.mean(0)) / Z.std(0)
U, S, Vt = np.linalg.svd(Z, full_matrices=False)
P = U[:, :2] * S[:2]
ev = S ** 2 / (S ** 2).sum()
fig, ax = plt.subplots(figsize=(3.4, 2.9))
for lab, c, name in [(0, BLUE, "Normal control"), (1, ORANGE, "AD")]:
    m = lat.label.values == lab
    ax.scatter(P[m, 0], P[m, 1], s=9, color=c, alpha=0.75, lw=0.4, edgecolor="white", label=name)
ax.set_xlabel(f"PC1 of MOVE latent z ({ev[0]:.0%})")
ax.set_ylabel(f"PC2 ({ev[1]:.0%})")
ax.legend(frameon=False)
plt.savefig(f"{F}/Fig7.png")
plt.close()
print("figures written")
