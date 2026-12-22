# On-Chain Fraud Detection — Temporal GNN & AML Intelligence System

**Temporal Graph Fraud Detection** · 203K Transactions · 234K Edges · 49 Timesteps · GraphSAGE | XGBoost | Random Forest | SHAP

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyG-2.5+-3C2179?style=for-the-badge&logo=pyg&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![Neo4j](https://img.shields.io/badge/Neo4j-5-4581C3?style=for-the-badge&logo=neo4j&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-7-DC382D?style=for-the-badge&logo=redis&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

[Architecture](#architecture) · [Runbook](#operations-runbook--demo-guide) · [Data Dictionary](#data-dictionary) · [Model Card](#model-card) · [Eval Report](#measured-temporal-split-results-steps-4049)

---

> [!CAUTION]
> **Compliance Disclaimer** — This system is a **research and portfolio demonstration only**. It is NOT a certified AML/CFT compliance tool, a regulated financial product, or a legally defensible fraud-detection system. It must not be used for regulatory reporting, enforcement decisions, or any purpose requiring compliance with financial regulations (BSA, FinCEN, EU AMLD, or equivalent). The authors disclaim all liability for any such use.

> [!NOTE]
> **Scope, contribution & status.** Originally built as a collaborative project; this fork is my independent continuation—covering temporal-split Elliptic evaluation (`scripts/eval_elliptic.py`), inductive checkpoint training (`scripts/run_gnn_training.py`), FastAPI hardening & bug fixes (`api/`), React live API wiring, and verification tests.
>
> Measured results (temporal-split evaluation of LR, RF, XGBoost and GraphSAGE on the 165 raw Elliptic features) come from `scripts/eval_elliptic.py`, and the committed serving checkpoints (`checkpoints/best_model.pt`, `checkpoints/scaler.pkl`, `checkpoints/xgb_baseline.pkl`, `checkpoints/model_config.json`) are validated in `results/serving_checkpoints.json`. In the API, "wallet" and "address" mean Elliptic transaction IDs (integer `txId`), not blockchain addresses; latency/scale targets (`p50 <500 ms` cached, `p95 <5 s`) are design targets, not benchmark measurements.
>
> **Frontend and API status.** `WalletLookup` and `Admin -> SystemHealth` in `frontend/client` (React + TypeScript + Vite) query the live FastAPI backend through `/api/` (`vite.config.ts` / `nginx.conf`); `Overview`, `ClusterExplorer`, and `TransactionPath` are labeled static demo views. Backend routes are verified in `tests/unit/test_api*.py` (fake Neo4j and Redis drivers).

---

## Quick Start & Repo Layout

```bash
# Install dependencies
pip install -r requirements.txt

# Run standalone temporal-split evaluation (no Neo4j / Docker required)
python scripts/eval_elliptic.py --raw data/raw --out results/elliptic_all --gnn --gnn-feats all --layers 3 --seeds 3

# Verify README eval block matches saved results JSON
python scripts/make_eval_report.py --check

# Launch full stack (Neo4j, Redis, FastAPI, React dashboard)
docker compose up --build
```

| Directory | Purpose |
|---|---|
| `src/etl/` | Raw Elliptic CSV ingestion into Neo4j |
| `src/features/` | Engineered graph/temporal features and PyG `Data` export |
| `src/models/` | GraphSAGE, GAT, Focal Loss, tabular baselines, and training loops |
| `src/explain/` | GNNExplainer, SHAP (Tree/Kernel), and rationale generator |
| `src/serving/` | Batch Neo4j scoring and Redis cache flush |
| `api/` | FastAPI service (`/wallet`, `/cluster`, `/score`, `/explain`, `/health`) |
| `scripts/` | Standalone evaluation, checkpoint training, and report sync scripts |
| `frontend/client/` | React 19 + TypeScript + Vite AML dashboard |
| `tests/` | Unit tests (`pytest`) and integration/load test harnesses |

---

## Overview

<table>
<tr>
<td width="60%">

A **Graph Neural Network** pipeline for detecting illicit Bitcoin transactions, built on the [Elliptic Bitcoin Transaction Dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set).

The system ingests raw transaction graphs into **Neo4j**, engineers temporal & structural features, trains **GraphSAGE** with **PyTorch Geometric** alongside **XGBoost** and **Random Forest** baselines, and serves real-time risk scores through a **FastAPI** backend with **Redis** caching — paired with a **React 19** dashboard where `WalletLookup` and `Admin -> SystemHealth` query live `/api/` endpoints (`Overview`, `ClusterExplorer`, and `TransactionPath` are labeled static demo views).

**Key Numbers:**
| | |
|---|---|
| 🔢 **Transactions** | 203,769 nodes |
| 🔗 **Edges** | 234,355 directed BTC flows |
| ⏱️ **Temporal Snapshots** | 49 timesteps |
| 📊 **Features** | 165 raw (f1 = time step, excluded) |
| **Inference Latency** | not measured (design target: <500ms cached) |

</td>
<td width="40%">

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'primaryColor': '#4D6AF5', 'edgeLabelBackground':'#0D1117'}}}%%
graph TD
    A[🔗 Bitcoin Blockchain] -->|Raw txns| B[Neo4j Graph DB]
    B -->|PyG Export| C[Feature Engineering]
    C --> D[GraphSAGE / XGBoost]
    D -->|Scores| E[FastAPI + Redis]
    E -->|REST API| F[React Dashboard]
    F -->|Sigma.js| G[🕸️ Graph Viz]
    F -->|Recharts| H[📊 Analytics]

    style A fill:#1a1a2e,stroke:#4D6AF5,color:#fff
    style B fill:#1a1a2e,stroke:#4581C3,color:#fff
    style C fill:#1a1a2e,stroke:#00D4AA,color:#fff
    style D fill:#1a1a2e,stroke:#9333EA,color:#fff
    style E fill:#1a1a2e,stroke:#EE4C2C,color:#fff
    style F fill:#1a1a2e,stroke:#61DAFB,color:#fff
    style G fill:#1a1a2e,stroke:#F59E0B,color:#fff
    style H fill:#1a1a2e,stroke:#F59E0B,color:#fff
```

</td>
</tr>
</table>

---

## Architecture

<div align="center">

```mermaid
%%{init: {'theme': 'dark'}}%%
flowchart LR
    subgraph Data["🗄️ Data Layer"]
        NEO[("Neo4j 5\n+ APOC/GDS")]
        RED[("Redis 7\nCache")]
    end

    subgraph ML["🧠 ML Pipeline"]
        FE[Feature\nEngineering]
        GS[GraphSAGE]
        GA[GAT]
        EX[GNNExplainer]
    end

    subgraph API["⚡ Serving Layer"]
        FA[FastAPI\nInference]
    end

    subgraph UI["🎨 Frontend"]
        RC[React 19\nDashboard]
        SG[Sigma.js\nGraph Viz]
        CH[Recharts\nAnalytics]
    end

    NEO --> FE --> GS & GA
    GS & GA --> FA
    EX --> FA
    FA <--> RED
    FA --> RC
    RC --> SG & CH

    style NEO fill:#1e293b,stroke:#4581C3,color:#fff
    style RED fill:#1e293b,stroke:#DC382D,color:#fff
    style FE fill:#1e293b,stroke:#00D4AA,color:#fff
    style GS fill:#1e293b,stroke:#9333EA,color:#fff
    style GA fill:#1e293b,stroke:#9333EA,color:#fff
    style EX fill:#1e293b,stroke:#F59E0B,color:#fff
    style FA fill:#1e293b,stroke:#EE4C2C,color:#fff
    style RC fill:#1e293b,stroke:#61DAFB,color:#fff
    style SG fill:#1e293b,stroke:#4D6AF5,color:#fff
    style CH fill:#1e293b,stroke:#4D6AF5,color:#fff
```

</div>

### Tech Stack

<div align="center">

| Layer | Technology | Purpose |
|:---:|:---|:---|
| 🗄️ **Graph Store** | Neo4j 5 + APOC + GDS | Native graph storage, community detection, path queries |
| ⚡ **Cache** | Redis 7 | Score caching |
| 🧠 **ML Models** | PyTorch Geometric 2.5+ | GraphSAGE (primary), GAT (secondary), GNNExplainer |
| 🔬 **Explainability** | SHAP + GNNExplainer | Per-node feature attribution, subgraph explanations |
| 🚀 **API** | FastAPI + Pydantic v2 | Type-safe ML inference endpoints |
| 🎨 **Dashboard** | React 19 + Vite | Interactive graph viz (Sigma.js), analytics (Recharts) |
| 🐳 **Orchestration** | Docker Compose | Full-stack containerized deployment (`neo4j`, `redis`, `fastapi`, `dashboard`, `batch-job`) |

</div>

### End-to-End Data Flow & Design Decisions

1. **ETL (`src/etl/load_neo4j.py`)**: Loads Elliptic CSVs into Neo4j (`Transaction` nodes, `FLOWS_TO` edges). `txId` is stored as an **integer** (API string IDs are converted to integers; non-numeric IDs return `404`).
2. **Features & Graph (`src/features/engineer.py`, `src/features/build_pyg.py`)**: Exports `data/processed/features_combined.parquet` and constructs the PyG `Data` object with temporal step masks.
3. **Training (`scripts/run_gnn_training.py`, `scripts/save_xgb_baseline.py`)**: Writes `checkpoints/best_model.pt` and `checkpoints/xgb_baseline.pkl` (SHAP baseline for `/explain`).
4. **Batch Scoring (`src/serving/score_batch.py`)**: Writes `risk_score`, `predicted_label`, `confidence`, and 128-d `embedding` back to Neo4j and flushes Redis.
5. **Serving (`api/`)**: FastAPI (`127.0.0.1:8000`) reads pre-scored properties from Neo4j (with 1-hour Redis caching on `/wallet/{address}`); only `POST /explain/{address}` runs the model on demand.

| Design Decision | Choice | Rationale |
|:---|:---|:---|
| **Temporal Split** | Train steps 1–34, val 35–39, test 40–49 | Prevents temporal look-ahead leakage |
| **Primary Metric** | PR-AUC on the illicit class | Only ~2% of all nodes (~10% of labelled nodes) are illicit |
| **Inductive GraphSAGE** | Trained strictly on steps ≤34 subgraph | Excludes test nodes from message passing and BatchNorm |
| **Score Cache** | Redis (`v2:score:` prefix, 3600 s TTL) | Flushed automatically after batch scoring |

---

## Models

<div align="center">

```
┌──────────────────────────────────────────────────────────────────┐
│                      MODEL HIERARCHY                             │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌─────────────┐    ┌─────────────┐    ┌──────────────────┐    │
│   │  GraphSAGE  │    │     GAT     │    │  GNNExplainer    │    │
│   │  (Primary)  │    │ (Secondary) │    │  (Interpret.)    │    │
│   ├─────────────┤    ├─────────────┤    ├──────────────────┤    │
│   │ Inductive   │    │ Attention   │    │ Subgraph masks   │    │
│   │ 2-layer     │    │ Multi-head  │    │ Feature attrib.  │    │
│   │ Mean agg.   │    │ 8 heads     │    │ SHAP values      │    │
│   └──────┬──────┘    └──────┬──────┘    └────────┬─────────┘    │
│          │                  │                     │              │
│          └──────────┬───────┘                     │              │
│                     ▼                             │              │
│            ┌────────────────┐                     │              │
│            │  Risk Score    │◄────────────────────┘              │
│            │  [0.0 — 1.0]  │                                    │
│            └────────────────┘                                    │
│                                                                  │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │  BASELINES: Logistic Reg. │ Random Forest │ XGBoost     │   │
│   └─────────────────────────────────────────────────────────┘   │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

</div>

> [!NOTE]
> Measured on the temporal split (see [Measured Temporal-Split Results](#measured-temporal-split-results-steps-4049), generated from saved runs): the tree baselines outperform the GraphSAGE configurations tested here, and every model collapses after the dark-market shutdown (time step 43). An inductive-generalization advantage for GNNs is not demonstrated by this repository.

---

## Quick Start

<details>
<summary><b>Prerequisites</b></summary>
<br/>

- **Docker Desktop** (for Neo4j + Redis containers)
- **Python 3.11+** with `pip`
- **Node.js 18+** with `npm`
- **Kaggle CLI** (`pip install kaggle`) with API key configured

</details>

```bash
# 1. Clone, install dependencies & configure
git clone https://github.com/RaajitSingh1306/On-Chain-Fraud-Detection-System.git
cd On-Chain-Fraud-Detection-System
pip install -r requirements.txt
pip install -r requirements-dev.txt   # optional: pytest & verification tools
cp .env.example .env                # fill in secrets (see Runbook for key generation)

# 2. Start Neo4j + Redis & download Elliptic dataset
docker compose up neo4j redis -d
bash scripts/download_elliptic.sh   # Windows PowerShell: .\scripts\download_elliptic.ps1

# 3. ETL, feature engineering & batch scoring
export NEO4J_URI=bolt://localhost:7687   # PowerShell: $env:NEO4J_URI="bolt://localhost:7687"
python src/etl/load_neo4j.py
python src/features/engineer.py
python src/features/build_pyg.py
docker compose --profile batch run --rm batch-job

# 4. Launch API + React 19 Dashboard
docker compose up fastapi dashboard -d
# Open http://localhost:3000 in your browser (API docs at http://localhost:8000/docs)
```

> [!TIP]
> See the [Operations Runbook & Demo Guide](#operations-runbook--demo-guide) below for checkpoint retraining, offline CI/unit testing (`26` tests), cache management, and troubleshooting.

---

## Project Structure

```text
On-Chain-Fraud-Detection-System/
├── .github/workflows/ci.yml       # GitHub Actions CI (make_eval_report.py --check + pytest)
├── api/                           # FastAPI Serving Layer
│   ├── main.py                    #   App factory + CORS/auth/SlowAPI middleware
│   ├── deps.py                    #   Neo4j / Redis dependency injection
│   ├── middleware/auth.py         #   API key verification guard
│   ├── models/                    #   Pydantic v2 request/response schemas
│   └── routers/                   #   wallet.py, cluster.py, score.py, explain.py, health.py
├── checkpoints/                   # Committed serving artifacts (best_model.pt, scaler.pkl, xgb_baseline.pkl, model_config.json)
├── results/                       # Saved evaluations (elliptic_all/, elliptic_local/, serving_checkpoints.json)
├── src/                           # ML Pipeline
│   ├── etl/load_neo4j.py          #   Idempotent Elliptic → Neo4j loader
│   ├── explain/                   #   GNNExplainer + SHAP attribution helpers
│   ├── features/                  #   Feature engineering + PyG graph builder
│   ├── models/                    #   GraphSAGE & GAT model definitions
│   └── serving/                   #   Batch scoring pipeline
├── frontend/                      # React 19 Dashboard
│   └── client/                    #   Vite + Sigma.js + Recharts + Zustand + nginx.conf
├── scripts/                       # Automation & Evaluation Scripts
│   ├── download_elliptic.{sh,ps1} #   Dataset download
│   ├── eval_elliptic.py           #   Temporal-split baseline & GraphSAGE evaluation
│   ├── run_gnn_training.py        #   Inductive checkpoint training (steps <= 34)
│   ├── save_xgb_baseline.py       #   XGBoost SHAP baseline exporter
│   ├── make_eval_report.py        #   Syncs & verifies <!-- EVAL-REPORT --> in README.md (--check)
│   └── validate_scores.py         #   Score distribution sanity checks
├── tests/                         # Test Suite
│   ├── unit/                      #   26 offline unit tests (fake Neo4j & Redis)
│   ├── integration/               #   Integration tests
│   └── load/                      #   Locust script (no results recorded)
├── Dockerfile.api                 # Non-root FastAPI container definition
├── docker-compose.yml             # Service orchestration (neo4j, redis, fastapi, dashboard, batch-job)
├── fresh_clone_test.sh            # Clean-clone verification script
├── requirements.txt               # Python 3.11+ dependencies
├── requirements-dev.txt           # Dev/test dependencies
├── .env.example                   # Environment variable template
└── LICENSE                        # MIT License
```

---

## API Reference

<div align="center">

| Method | Endpoint | Description | Cache |
|:---:|:---|:---|:---:|
| `GET` | `/wallet/{address}` | Risk score, label, confidence, time step, community | ✅ Redis (1 h) |
| `GET` | `/wallet/{address}/subgraph` | 2-hop neighborhood (max 200 nodes; requires APOC) | ❌ |
| `GET` | `/wallet/path/find?src=...&dst=...` | Shortest directed path between addresses (≤10 hops) | ❌ |
| `GET` | `/cluster/list` | Top communities ranked by avg risk | ❌ |
| `GET` | `/cluster/{id}` | Community detail with top 20 wallets | ❌ |
| `POST` | `/score` | Batch lookup of stored scores (max 1,000 IDs) | ❌ |
| `POST` | `/explain/{address}` | GNNExplainer subgraph + SHAP attribution (503 if checkpoints missing) | ❌ |
| `GET` | `/health` | Public liveness probe | ❌ |
| `GET` | `/health/detailed` | Neo4j + Redis connectivity probe (requires API key) | ❌ |

</div>

---

## Data Dictionary

### Elliptic Graph & Parquet Schema (`data/processed/features_combined.parquet`, shape `203,769 × 171`)

- **Class distribution**: ~2% illicit (`"1"`), ~21% licit (`"2"`), ~77% `"unknown"` (~47,000 labelled transactions across 49 temporal snapshots; all edges connect nodes within the same time step).
- **Raw node properties**: `txId` (anonymized transaction ID; integer in Neo4j, string in Parquet/URLs), `timeStep` (`[1, 49]`), `class` (`{"1", "2", "unknown"}`), `f1..f94` (local features; `f1` duplicates time step and is dropped during modelling), `f95..f166` (1-hop aggregated neighbor features).
- **Engineered node features (8 columns)**:
  - `tx_freq` (`float32`): total in+out degree (`[0, ∞)`).
  - `amount_mean` (`float32`): mean BTC amount proxy per time step (derived from `f93`).
  - `amount_skew` (`float32`): skewness of amounts per time step.
  - `address_age` (`float32`): time step of first appearance (`[1, 49]`).
  - `clustering_coeff` (`float32`, Neo4j GDS): local triangle clustering coefficient (`[0.0, 1.0]`).
  - `burst_score` (`float32`): z-score of transaction count vs trailing average.
  - `pageRank` (`float32`, Neo4j GDS): PageRank centrality (`[0.0, 1.0]`).
  - `communityId` (`int`, Neo4j GDS): Louvain community ID (non-deterministic across GDS runs — always run `engineer.py` end-to-end so Parquet exports match Neo4j).
- **Batch-scored Neo4j properties**: `risk_score` (`P(illicit) ∈ [0, 1]`), `predicted_label` (`{"illicit", "licit", "unknown"}`), `confidence` (`max(softmax) ∈ [0.5, 1.0]`), `embedding` (`float[128]`).
- **Relationships**: `FLOWS_TO` (real directed BTC transaction flow) and `SYNTHETIC_FLOW` (random edges generated by `scripts/inflate_neo4j.py` for 10M+ scale testing only; excluded from all accuracy metrics).

---

## Model Card

- **Model**: GraphSAGE Fraud Classifier v1.0 (`checkpoints/best_model.pt`, `checkpoints/scaler.pkl`, `checkpoints/model_config.json` + `checkpoints/xgb_baseline.pkl`). Inductive PyTorch Geometric node classifier trained on labelled Elliptic transactions in time steps 1–34 (`in_channels=165`, `test PR-AUC 0.486`).
- **Intended Use**: Portfolio and research demonstration of temporal GNN vs tabular AML modeling. **Never** for regulatory reporting, enforcement, or automated blocking without human review.
- **Explainability Modes**: `GNNExplainer` (on-demand subgraph & feature masks), `SHAP TreeExplainer` (exact attribution on the XGBoost baseline), and `SHAP KernelExplainer` (black-box feature approximation that does not capture message-passing topology).
- **Known Failure Modes & Ethical Caveats**:
  1. **Post-shutdown concept drift**: All models collapse at time step 43 (dark-market shutdown).
  2. **High-volume exchange false positives**: Legitimate exchanges resemble mixers structurally (high `tx_freq` and `burst_score`) and can be falsely flagged.
  3. **Unknown-node neighborhood noise**: 77% of nodes are unlabelled (`unknown`); message passing across unlabelled neighbors adds boundary variance.
  4. **Anonymized identifiers**: All `txId`s are anonymized integers with no PII; real blockchain deployment requires entity resolution / UTXO clustering.

---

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

---

## Operations Runbook & Demo Guide

### Offline Verification, CI & Checkpoint Retraining

GitHub Actions (`.github/workflows/ci.yml`) and `fresh_clone_test.sh` run the README report check and the **26 offline unit tests** (fake Neo4j/Redis drivers; no live containers required) on every push:

```bash
# Offline verification & unit tests (26 tests)
python scripts/make_eval_report.py --check && python -m pytest -q

# Optional: retrain serving checkpoints (inductive steps <= 34 -> best_model.pt + xgb_baseline.pkl)
python scripts/run_gnn_training.py --raw data/raw

# Validate batch-scored Neo4j distribution & query API
python scripts/validate_scores.py
curl -H "X-API-Key: <API_KEY>" http://localhost:8000/wallet/<txId>
```

> Generate strong secrets for `.env` with `python -c "import secrets; print(secrets.token_hex(32))"`.

### Troubleshooting & Load Testing

| Symptom | Cause | Fix |
|:---|:---|:---|
| `401 Unauthorized` | Missing or wrong `X-API-Key` | Pass the `API_KEY` configured in `.env` |
| `404 Address not found` | Non-integer ID or graph not loaded | `txId`s are integers; verify `MATCH (t:Transaction {txId: 123}) RETURN t` |
| Scores all `null` / `"unknown"` | Batch scoring job not executed | Run `docker compose --profile batch run --rm batch-job` |
| `503` on `POST /explain/{address}` | Missing checkpoint artifacts | Generate `checkpoints/best_model.pt` and `checkpoints/xgb_baseline.pkl` |
| `500` on `/wallet/{address}/subgraph` | Neo4j APOC plugin not active | Verify `NEO4J_PLUGINS` in `docker-compose.yml` |
| Stale `/wallet/{address}` scores | Redis cache (`v2:score:`, 3600 s TTL) | Run `docker compose exec redis redis-cli -a $REDIS_PASSWORD FLUSHDB` |

- **Load testing template**: `tests/load/locustfile.py` (`locust -f tests/load/locustfile.py --host http://localhost:8000 --users 50 --spawn-rate 5 --run-time 120s --headless` after replacing `SAMPLE_ADDRESSES` with loaded `txId`s; no load-test results are recorded).
- **Demo order of evidence**: (1) Walk through the measured temporal-split PR-AUC table and step-43 collapse above; (2) demonstrate live Neo4j graph endpoints (`/wallet/{txId}`, `/subgraph`, `/path/find`, `/cluster/list` via `/docs` when `ENV != production`) and the live-wired `WalletLookup` & `Admin -> SystemHealth` views in `frontend/client` (noting `Overview`, `ClusterExplorer`, `TransactionPath`, and the remaining admin pages—Batch Job Manager, Feature Audit, Load Test Results—are labeled static demo views/stubs).

---

## Security & Auth

FastAPI requires an `X-API-Key` header (constant-time comparison), validates inputs with Pydantic and path patterns, enforces SlowAPI rate limiting (`120/minute` default via `RATE_LIMIT`), uses parameterised Cypher (the only interpolated value is a validated integer hop bound), allows CORS from `http://localhost:3000` only, and runs as a non-root user in `Dockerfile.api`. Not implemented: BFF/JWT, TLS termination, or read-only Neo4j user.

---

## Contributing

This is a portfolio project. If you have suggestions or find issues:

1. **Fork** the repository
2. Create a feature branch (`git checkout -b feat/amazing-improvement`)
3. Commit your changes (`git commit -m 'feat: add amazing improvement'`)
4. Push to the branch (`git push origin feat/amazing-improvement`)
5. Open a **Pull Request**

---

## License

This project is licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Raajit Singh`) and is intended for research and portfolio demonstration purposes only.

---

Originally built as a collaborative project; this fork is my personal continuation and experiment.
