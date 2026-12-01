# MOBD — Multi-Omics Biomarker Discovery with graph attention, variational embedding, chaos-penalized ElasticNet and Storey FDR

Reference implementation for *"Multi-Omics Graph Embedding with Chaos-Penalized Sparse Regression for Alzheimer's Disease"* (Kang, Park & Jeon).

```
feature graph ─► masked-node GAT (GATv2, label-free) ─► MOVE (PoE VAE) ─► z
      │                                                               │
      └─► interaction screening (Fisher-z differential correlation) ─►├─► chaos-penalized ElasticNet
                                                                      │     (logistic-map L1 weights)
                                       measured features x ──────────►┘          │
                                                     pooled-permutation p ─► Storey q (FDR)
```

## Requirements
Python ≥ 3.10 with `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib` (see `requirements.txt`).
No deep-learning framework is needed: GAT, MOVE and the MOGONET comparator use the small
autograd engine in `mobd/autograd.py` (gradients verified by `tests/test_gradients.py`).

## Quick start
```python
from mobd.pipeline import MOBD, MOBDConfig
m = MOBD(MOBDConfig(seed=0))                 # defaults = Table 1 of the paper
m.fit(X_train, y_train, modality, feature_names)   # modality: int omics index per column
prob = m.predict_proba(X_test)
table = m.results_table()                    # coef, selection frequency, p, Storey q
```
Optional curated prior edges (PPI, miRNA–target pairs) can be passed as `prior_edges=[(i, j), ...]`.

## Chaos penalty
For ensemble round *b* the L1 weight of feature *j* is `1 + κ(2c_j^(b) − 1)`, where
`c^(b+1) = r c^(b) (1 − c^(b))` (logistic map, r = 4). κ = 0 gives the ordinary ElasticNet;
`weights="uniform"` gives randomized-lasso weights for comparison. See `mobd/chaos_en.py`.

## Reproducing the paper
```bash
python tests/test_gradients.py                                   # gradient + KKT checks
python scripts/run_simulation.py --reps 20 --out results/simulation.csv
python scripts/run_sensitivity.py --reps 3 --out results/sens_0.csv
python scripts/run_stability.py --reps 20
git clone https://github.com/txWang/MOGONET                      # public ROSMAP benchmark
python scripts/run_rosmap.py --data MOGONET/ROSMAP --mode split
python scripts/run_rosmap.py --data MOGONET/ROSMAP --mode cv --folds 5 --repeats 2
python scripts/run_rosmap.py --data MOGONET/ROSMAP --mode full
python scripts/make_overview.py && python scripts/make_figures.py
python scripts/make_tables.py > results/tables.tex
```
Runtimes on a 2-core CPU: ~3.5 min per simulation replicate, ~15 min per sensitivity replicate,
~10 min per ROSMAP fold (all methods). The `results/` folder contains the tables used in the paper.

## Manuscript-to-code map
| manuscript (Section II) | code |
|---|---|
| feature graph $\mathcal G$ ($k$, $r_{\min}$, prior edges) | `mobd/graph.py::build_feature_graph` |
| masked-node GAT, Eqs. (1)-(3), refined features $h'_{si}$ | `mobd/gat.py::MaskedGAT` |
| MOVE: product of experts, $\mathcal L_{\rm MOVE}$, $\mathcal L_{\rm total}$ | `mobd/move.py::MOVE` |
| differential-correlation screening $Z_{ij}$, design matrix $\mathbf D$ | `mobd/pipeline.py::MOBD._diffcorr`, `_design` |
| chaotic weights (logistic map) and chaos-penalized ElasticNet, FISTA | `mobd/chaos_en.py::LogisticMapChaos`, `fit_weighted_en`, `ChaosElasticNet` |
| inner CV, $\lambda_{\min}$, $\lambda_{1se}$ | `mobd/chaos_en.py::cv_select` |
| statistic $S_j$, pooled permutation $p$-values | `mobd/chaos_en.py::permutation_pvalues` |
| Storey $q$-values, $\hat\pi_0$ | `mobd/fdr.py::qvalues` |
| Algorithm 1 | `mobd/pipeline.py::MOBD.fit` |
| Tables II-IV and numbers quoted in the text | `scripts/make_tables.py` -> `results/tables.tex` |

## Layout
| file | content |
|---|---|
| `mobd/graph.py` | multi-omics feature graph |
| `mobd/gat.py` | `MaskedGAT` (used) and supervised `GAT` (kept for reference) |
| `mobd/move.py` | MOVE multi-modal VAE with cross-modal coherence |
| `mobd/chaos_en.py` | chaos-penalized ElasticNet (FISTA), CV, permutation & multi-split p-values |
| `mobd/fdr.py` | Storey q-values |
| `mobd/pipeline.py` | end-to-end `MOBD` estimator |
| `mobd/baselines.py` | Lasso/EN-LR, RF, SVM, MLP, MOGONET re-implementation |
| `mobd/simulate.py` | simulation with gold-standard main effects and interactions |

## License
MIT (see `LICENSE`).
