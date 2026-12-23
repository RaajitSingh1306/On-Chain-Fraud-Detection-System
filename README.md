# On-Chain Fraud Detection — Temporal GNN & AML Intelligence

**Status:** Partial   ·   **Demo:** none (local Docker stack + standalone evaluation; `Overview`, `ClusterExplorer`, and `TransactionPath` UI views are static demos)   ·   **Repo:** [GitHub](https://github.com/RaajitSingh1306/On-Chain-Fraud-Detection-System)

Detects illicit Bitcoin transactions on the Elliptic temporal graph (203,769 nodes, 234,355 edges, 49 time steps). On the temporal test split (steps 40–49), **XGBoost[all] reaches PR-AUC 0.670** (F1 `0.717`) vs **0.236** for logistic regression, **0.562 ± 0.007** for 2-layer GraphSAGE[local], and **0.491 ± 0.011** for 3-layer GraphSAGE[all] — every model collapses after the step-43 dark-market shutdown.

> **Research disclaimer:** Portfolio and research demonstration only; not a certified AML/CFT compliance tool.

## Problem

Cryptocurrency compliance and AML analysts must prioritize suspicious Bitcoin transactions for investigation before illicit funds leave the network. This project compares temporal **Graph Neural Networks (GraphSAGE)** against tabular tree baselines on a strict future-time split, paired with a Neo4j/Redis/FastAPI serving stack and React dashboard.

## Dataset

- **Source:** Elliptic Bitcoin Transaction Dataset via Kaggle (<https://www.kaggle.com/datasets/ellipticco/elliptic-data-set>).
- **Size & time range:** 203,769 transactions, 234,355 directed BTC edges across 49 temporal snapshots (all edges connect nodes within the same time step).
- **Target:** Binary class on labelled nodes (`1` = illicit ~2%, `2` = licit ~21%; remaining ~77% `unknown` excluded from training and scoring).
- **License:** Kaggle / Elliptic dataset terms (verify on the dataset page before redistribution).

## Data transformations

- **Features:** 165 raw features (`f2–f166`: 93 local, 72 1-hop aggregated neighbor features). `f1` duplicates the time step and is excluded. Neo4j GDS features (`tx_freq`, `clustering_coeff`, `burst_score`, `pageRank`, `communityId`) exist in `src/features/engineer.py` for graph exploration but were **not** used in the saved temporal-split evaluation.
- **Time-based split:** Train steps 1–34, Validation steps 35–39, Test steps 40–49.
- **Leakage checks:** GraphSAGE trains **inductively** on the step 1–34 subgraph (no test nodes in message passing or BatchNorm), standardized with train-only statistics. Early stopping uses validation PR-AUC.

## Data limitations

- **Low label coverage:** ~77% of transactions are `unknown`, adding boundary noise during message passing.
- **Severe concept drift:** All models collapse after time step 43 (dark-market shutdown).
- **Anonymized IDs:** API "wallet"/"address" routes take integer Elliptic `txId`s, not real blockchain addresses.
- **Scale-testing edges:** `scripts/inflate_neo4j.py` adds `SYNTHETIC_FLOW` edges purely for Neo4j load testing (excluded from accuracy metrics).

## Approach

- **Baselines:** Logistic Regression, Random Forest, and XGBoost on `local` (`f2–f94`) and `all` (`f2–f166`) features.
- **GNN models:** 2-layer `GraphSAGE[local]` and 3-layer `GraphSAGE[all]` (3 seeds each), plus serving checkpoint `checkpoints/best_model.pt` (`in_channels=165`, test PR-AUC `0.486`) and `checkpoints/xgb_baseline.pkl` (test PR-AUC `0.672`).
- **Why reported honestly:** No GNN configuration tested here beat the tree baselines (`XGB[all]` `0.670` vs `GraphSAGE3L[all]` `0.491`), so both are served side by side with `GNNExplainer` and `SHAP`.

## System design and implementation

```mermaid
flowchart LR
    A[Elliptic CSVs] --> B[ETL & Features<br/>load_neo4j.py / engineer.py]
    B --> C[Neo4j 5 + PyG Graph<br/>build_pyg.py]
    C --> D[GraphSAGE / XGBoost<br/>run_gnn_training.py]
    D --> E[FastAPI + Redis Cache<br/>api/main.py]
    E --> F[React 19 Dashboard<br/>frontend/client/]
```

| Layer | Stack |
| --- | --- |
| Graph & ML | PyTorch, PyTorch Geometric (GraphSAGE/GAT/GNNExplainer), XGBoost, scikit-learn, SHAP |
| Data & Serving | Neo4j 5 (APOC/GDS), Redis 7, FastAPI, Pydantic v2, SlowAPI |
| Frontend & Ops | React 19, Vite, Sigma.js, Recharts, Docker Compose, GitHub Actions CI |

## Repository layout

```text
On-Chain-Fraud-Detection-System/
├── api/                 # FastAPI service (/wallet, /cluster, /score, /explain, /health)
├── src/                 # ETL, feature engineering, GraphSAGE/GAT, explainability, batch scoring
├── scripts/             # eval_elliptic.py, run_gnn_training.py, make_eval_report.py, validate_scores.py
├── checkpoints/         # best_model.pt, scaler.pkl, xgb_baseline.pkl, model_config.json
├── results/             # elliptic_all/, elliptic_local/, serving_checkpoints.json
├── frontend/client/     # React 19 dashboard (WalletLookup & SystemHealth live-wired)
└── tests/unit/          # 26 offline unit tests (fake Neo4j/Redis drivers)
```

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt -r requirements-dev.txt

# 2. Offline verification & unit tests (no Neo4j / Docker required; matches CI)
python scripts/make_eval_report.py --check
python -m pytest -q

# 3. Full Docker stack (Neo4j, Redis, FastAPI :8000, React dashboard :3000)
cp .env.example .env          # fill in secrets
docker compose up neo4j redis -d
bash scripts/download_elliptic.sh   # PowerShell: .\scripts\download_elliptic.ps1
docker compose up fastapi dashboard -d
```

**Expected output:** `make_eval_report.py --check` prints `PASS      README.md eval block matches results JSON.` and `pytest -q` passes 26 offline unit tests.

## Results and findings

<!-- EVAL-REPORT:START -->
## Measured Temporal-Split Results (Steps 40–49)

_Generated by `scripts/make_eval_report.py` from `results/elliptic_all`, `results/elliptic_local`. Do not edit numbers by hand._

### Setup

- **Dataset:** Elliptic Bitcoin transaction graph, 203,769 transactions, 234,355 edges, 49 time steps. Labelled nodes only (unknown class excluded from training and scoring).
- **Split (by time step):** train 1-34, validation 35-39, test 40-49. All edges join transactions in the same time step.
- **Features:** f2-f166 (f1 is the time step and is excluded): 93 local (f2-f94) and 72 aggregated one-hop (f95-f166). Graph features from Neo4j GDS (tx_freq, clustering_coeff, burst_score, pageRank) were **not** used in these runs.
- **Threshold:** F1, precision and recall use the threshold that maximises F1 on validation, applied unchanged to test.
- **GraphSAGE:** trained inductively on the subgraph of steps 1-34 (no test nodes in message passing or BatchNorm), standardised with train-only statistics, early stopping on validation PR-AUC. One hyperparameter set, no sweep.
- **Primary metric:** PR-AUC on the illicit class. 95% intervals are bootstrap resamples of test transactions.

### Test Results (Steps 40–49)

| Model | Test PR-AUC | F1 | Precision | Recall | Val PR-AUC | PR-AUC steps <=42 | PR-AUC steps >42 |
|---|---|---|---|---|---|---|---|
| LR[local] | 0.155 [0.140, 0.170] | 0.368 | 0.263 | 0.616 | 0.323 | 0.383 | 0.034 |
| RF[local] | 0.659 [0.622, 0.690] | 0.696 | 0.920 | 0.560 | 0.951 | 0.878 | 0.031 |
| XGB[local] | 0.652 [0.615, 0.685] | 0.671 | 0.925 | 0.527 | 0.956 | 0.870 | 0.042 |
| LR[all] | 0.236 [0.214, 0.266] | 0.345 | 0.271 | 0.473 | 0.563 | 0.537 | 0.056 |
| RF[all] | 0.669 [0.632, 0.699] | 0.715 | 0.914 | 0.586 | 0.957 | 0.881 | 0.047 |
| XGB[all] | 0.670 [0.632, 0.701] | 0.717 | 0.906 | 0.593 | 0.962 | 0.884 | 0.041 |
| GraphSAGE3L[all], mean of 3 seeds | 0.491 +/- 0.011 | 0.519 | 0.686 | 0.417 | 0.803 | 0.705 | 0.044 |
| GraphSAGE2L[local], mean of 3 seeds | 0.562 +/- 0.007 | 0.552 | 0.562 | 0.543 | 0.832 | 0.786 | 0.031 |

Per-seed GraphSAGE test PR-AUC: GraphSAGE3L[all]: 0.482, 0.489, 0.503; GraphSAGE2L[local]: 0.554, 0.567, 0.566.
Baselines were re-run with fixed seeds in each saved run; the largest test PR-AUC difference between runs is 2.98e-07.

### Per Time Step (Test)

PR-AUC is n/a where a step has no illicit transactions. Steps with few illicit transactions are very noisy.

| step | n | illicit | XGB[all] PR-AUC | RF[all] PR-AUC | GraphSAGE3L[all] PR-AUC (mean) | GraphSAGE2L[local] PR-AUC (mean) |
|---|---|---|---|---|---|---|
| 40 | 1211 | 112 | 0.768 | 0.759 | 0.600 | 0.649 |
| 41 | 1132 | 116 | 0.966 | 0.963 | 0.637 | 0.805 |
| 42 | 2154 | 239 | 0.893 | 0.892 | 0.809 | 0.839 |
| 43 | 1370 | 24 | 0.040 | 0.047 | 0.032 | 0.026 |
| 44 | 1591 | 24 | 0.038 | 0.044 | 0.033 | 0.022 |
| 45 | 1221 | 5 | 0.013 | 0.011 | 0.010 | 0.009 |
| 46 | 712 | 2 | 0.258 | 0.506 | 0.103 | 0.341 |
| 47 | 846 | 22 | 0.046 | 0.041 | 0.074 | 0.036 |
| 48 | 471 | 36 | 0.176 | 0.183 | 0.270 | 0.124 |
| 49 | 476 | 56 | 0.227 | 0.256 | 0.124 | 0.133 |

### Findings & Caveats

- Best baseline on test PR-AUC: **XGB[all]** at 0.670 (validation 0.962). The validation-to-test gap is the temporal shift.
- RF[all] first drops below 0.5 per-step PR-AUC (with at least 10 illicit transactions) at **time step 43**; the literature places the dark-market shutdown at step 43.
- Feature set `local`: best tree (RF[local]) 0.659 vs GraphSAGE2L[local] 0.562 +/- 0.007; the GraphSAGE mean is below the lower bound of the tree's 95% interval [0.622, 0.690].
- Feature set `all`: best tree (XGB[all]) 0.670 vs GraphSAGE3L[all] 0.491 +/- 0.011; the GraphSAGE mean is below the lower bound of the tree's 95% interval [0.632, 0.701].
- **Caveats**: The two GraphSAGE runs differ in both depth and feature set; `src/models/sweep_config.yaml` was not run, so these results do not prove no GNN can beat trees; bootstrap CIs ignore temporal dependence; the 169-feature Neo4j GDS serving model was not evaluated; labels cover ~23% of nodes.

### Serving Checkpoints (`results/serving_checkpoints.json`)

- **Committed checkpoints (`checkpoints/best_model.pt`, `checkpoints/scaler.pkl`, `checkpoints/xgb_baseline.pkl`)** trained via `scripts/run_gnn_training.py` on `train 1-34 / val 35-39 / test 40-49` (seed `0`, `in_channels=165`):
  - `GraphSAGE` (3 layers, best epoch `130`): Val PR-AUC `0.784`, Test PR-AUC `0.486`, Val-tuned threshold `0.8933`, Test F1 `0.526` (P `0.675`, R `0.431`).
  - `xgb_baseline.pkl` (`XGBoost` SHAP baseline): Test PR-AUC `0.672`.

### Claim Table

| Claim | Evidence file | Caveat |
|---|---|---|
| Temporal-split tree baselines reach `0.670` Test PR-AUC (`XGB[all]`), outperforming `GraphSAGE2L[local]` (`0.562`) and `GraphSAGE3L[all]` (`0.491`) | `results/elliptic_all/metrics.json`, `results/elliptic_local/metrics.json` | All models collapse after time step 43 (dark-market shutdown); ~23% labelled nodes |
| Committed serving checkpoints (`best_model.pt`, `scaler.pkl`, `xgb_baseline.pkl`) match temporal-split GraphSAGE (`0.486`) and XGBoost (`0.672`) Test PR-AUC | `results/serving_checkpoints.json`, `tests/unit/test_api_explain.py` | 165 raw features (`f2..f166`); `amount_mean`/`amount_skew`/`address_age` time-step proxies excluded |
| `/explain/{address}` runs `GNNExplainer` over a 3-hop `k_hop_subgraph` off the event loop (`asyncio.to_thread`), and `/cluster/list` honours `sort` + SlowAPI rate limiting (`120/minute`) | `api/routers/explain.py`, `api/routers/cluster.py`, `api/main.py`, `tests/unit/test_api.py` | API unit tests use fake Neo4j/Redis drivers; live DB requires `docker compose up` |
| React `WalletLookup` & `Admin -> SystemHealth` query live FastAPI routes via `/api/` proxy | `frontend/client/src/pages/WalletLookup.tsx`, `frontend/client/src/pages/admin/SystemHealth.tsx`, `frontend/client/nginx.conf` | `Overview`, `ClusterExplorer`, and `TransactionPath` remain labeled static demo views |

### Reproduce Evaluation

```bash
python scripts/eval_elliptic.py --raw data/raw --out results/elliptic_all --gnn --gnn-feats all --layers 3 --seeds 3
python scripts/eval_elliptic.py --raw data/raw --out results/elliptic_local --gnn --gnn-feats local --layers 2 --seeds 3
python scripts/run_gnn_training.py --raw data/raw
python scripts/make_eval_report.py --check
```
<!-- EVAL-REPORT:END -->

**What didn't work:**
- **GraphSAGE vs tree baselines:** Neither tested GraphSAGE configuration beat `RF`/`XGB` on temporal test PR-AUC.
- **Post-shutdown collapse:** All models drop to ~`0.01–0.05` PR-AUC at steps 43–45.

## Project limitations

- **No measured latency/load results:** Target `<500 ms` cached latency is a design goal, not benchmarked (`tests/load/locustfile.py` has no saved run).
- **Partial live UI:** Only `WalletLookup` and `Admin -> SystemHealth` hit live FastAPI routes; other dashboard views are static demos.
- **No TLS/JWT:** Uses `X-API-Key` header authentication only.

## Possible upgrades

1. **Hyperparameter sweep & hybrid GNN+XGBoost:** Run `src/models/sweep_config.yaml` and test feeding GraphSAGE embeddings into XGBoost.
2. **Evaluate Neo4j GDS features:** Measure whether `pageRank`, `clustering_coeff`, and Louvain `communityId` improve temporal test PR-AUC.
3. **Wire remaining React views:** Connect `Overview`, `ClusterExplorer`, and `TransactionPath` to live `/cluster/*` and `/wallet/path/find` endpoints.
4. **Label-free drift alerting:** Monitor per-step score distributions and feature PSI to catch step-43-style regime shifts early.
5. **Run Locust benchmarks:** Record actual p50/p95 cached and uncached latency with live Neo4j and Redis.

## Credits

Originally built as a collaborative project. Contributors in git history:
- **Raajit Singh** (34 commits) — temporal-split evaluation, checkpoint training, FastAPI hardening, live UI wiring, and verification suite
- **SKYLINE217** (21 commits) — collaborative engineering contributions
- **Sumit** (2 commits) — collaborative engineering contributions

## License

[MIT License](LICENSE). Research and portfolio demonstration only.
