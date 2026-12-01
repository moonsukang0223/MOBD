"""Framework overview diagram (Fig. 1)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

INK, SUB, BLUE, ORANGE = "#1f1f1f", "#5c5c5c", "#257de0", "#f47230"
fig, ax = plt.subplots(figsize=(7.2, 2.9), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 40)
ax.axis("off")
boxes = [
    (1, "Multi-omics input", "mRNA / CpG / miRNA\nstandardised on\ntraining data"),
    (21, "Feature graph", "|Pearson r| kNN\n(+ curated prior\nedges, optional)"),
    (41, "Masked-node GAT", "GATv2 attention,\nlabel-free; refined\nfeatures h'"),
    (61, "MOVE", "PoE multi-modal VAE\nβ_KL, λ_cross;\nlatent z"),
    (81, "Chaos-ElasticNet", "inputs: x, x_i x_j, z;\nlogistic-map chaos\npenalty weights"),
]
for x, t, s in boxes:
    ax.add_patch(FancyBboxPatch((x, 17), 17, 19, boxstyle="round,pad=0.4,rounding_size=1.5",
                                fc="#f4f8fe", ec=BLUE, lw=1.2))
    ax.text(x + 8.5, 32.5, t, ha="center", va="center", fontsize=7.5, weight="bold", color=INK)
    ax.text(x + 8.5, 24.5, s, ha="center", va="center", fontsize=6.2, color=SUB, linespacing=1.3)
for x in (18.6, 38.6, 58.6, 78.6):
    ax.annotate("", xy=(x + 2.2, 26.5), xytext=(x, 26.5), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1))
# side branch: interaction screening
ax.add_patch(FancyBboxPatch((22, 1.5), 33, 10, boxstyle="round,pad=0.4,rounding_size=1.5", fc="#fff4ee", ec=ORANGE, lw=1.2))
ax.text(38.5, 6.5, "Interaction screening on graph edges:\nclass-specific Fisher-z differential\ncorrelation -> top-T candidate pairs",
        ha="center", va="center", fontsize=6.2, color=INK, linespacing=1.3)
ax.annotate("", xy=(29.5, 12.1), xytext=(29.5, 16.6), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1))
ax.annotate("", xy=(84, 16.6), xytext=(55.6, 11.5), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1))
ax.add_patch(FancyBboxPatch((63, 1.5), 35, 8, boxstyle="round,pad=0.4,rounding_size=1.5", fc="#f4f8fe", ec=BLUE, lw=1.2))
ax.text(80.5, 5.5, "Pooled-permutation p-values -> Storey q\n(FDR 0.05) + chaotic-ensemble prediction",
        ha="center", va="center", fontsize=6.2, color=INK, linespacing=1.3)
ax.annotate("", xy=(94, 10.1), xytext=(94, 16.6), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1))
plt.savefig("figures/Fig1.png", bbox_inches="tight", facecolor="white")
