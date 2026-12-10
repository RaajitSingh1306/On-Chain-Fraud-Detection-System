<div align="center">

<!-- Animated Header Banner -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0D1117,50:4D6AF5,100:00D4AA&height=220&section=header&text=On-Chain%20Fraud%20Detection&fontSize=42&fontColor=FFFFFF&animation=fadeIn&fontAlignY=35&desc=Graph%20Neural%20Network%20•%20AML%20Intelligence%20System&descSize=18&descAlignY=55&descColor=94A3B8" width="100%" />

<!-- Animated Typing SVG -->
<a href="https://github.com/RaajitSingh1306/On-Chain-Fraud-Detection-System">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=22&duration=3000&pause=1000&color=4D6AF5&center=true&vCenter=true&multiline=true&repeat=true&width=700&height=80&lines=Temporal+Graph+Fraud+Detection;203K+Transactions+%E2%80%A2+234K+Edges+%E2%80%A2+49+Timesteps;GraphSAGE+%7C+XGBoost+%7C+Random+Forest+%7C+SHAP" alt="Typing SVG" />
</a>

<br/>

<!-- Badges Row 1 — Status -->
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyG-2.5+-3C2179?style=for-the-badge&logo=pyg&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![Neo4j](https://img.shields.io/badge/Neo4j-5-4581C3?style=for-the-badge&logo=neo4j&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-7-DC382D?style=for-the-badge&logo=redis&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-Research%20Only-FFD700?style=for-the-badge)

<br/>

<!-- Badges Row 2 — Quick Links -->
[![Architecture](https://img.shields.io/badge/📐_Architecture-Docs-4D6AF5?style=flat-square)](docs/architecture.md)
[![Runbook](https://img.shields.io/badge/📖_Runbook-Guide-00D4AA?style=flat-square)](docs/runbook.md)
[![Data Dictionary](https://img.shields.io/badge/📊_Data-Dictionary-FF6B6B?style=flat-square)](docs/data_dictionary.md)
[![Model Card](https://img.shields.io/badge/🧠_Model-Card-9333EA?style=flat-square)](docs/model_card.md)
[![Eval Report](https://img.shields.io/badge/📈_Eval-Report-F59E0B?style=flat-square)](docs/eval_report.md)

</div>

---

> [!CAUTION]
> **Compliance Disclaimer** — This system is a **research and portfolio demonstration only**. It is NOT a certified AML/CFT compliance tool, a regulated financial product, or a legally defensible fraud-detection system. It must not be used for regulatory reporting, enforcement decisions, or any purpose requiring compliance with financial regulations (BSA, FinCEN, EU AMLD, or equivalent). The authors disclaim all liability for any such use.

> [!NOTE]
> **Scope and status.** Measured results (temporal-split evaluation of LR, RF, XGBoost and GraphSAGE on the 165 raw Elliptic features) come from `scripts/eval_elliptic.py` and are in `docs/eval_report.md`. The Neo4j/Redis/FastAPI/React layer is a serving demonstration: no trained checkpoint is committed, its scores have not been validated against those results, and its latency and scale figures are design targets, not measurements. In the API, "wallet" and "address" mean Elliptic transaction IDs (numeric), not blockchain addresses.
>
> **Frontend and API status.** The React pages in `frontend/client` are a UI prototype: they use static placeholder data and do not call the API. The API is covered by `tests/unit/test_api*.py` (fake Neo4j and Redis) and was smoke-tested against a live Neo4j 5 (APOC 5.26, GDS 2.13) with the full Elliptic graph loaded and nodes unscored. Training, batch scoring, `/explain` and the Docker `fastapi` image were not run.

---

## 🌐 Overview

<table>
<tr>
<td width="60%">

A **Graph Neural Network** pipeline for detecting illicit Bitcoin transactions, built on the [Elliptic Bitcoin Transaction Dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set).

The system ingests raw transaction graphs into **Neo4j**, engineers temporal & structural features, trains **GraphSAGE** and **GAT** models with **PyTorch Geometric**, and serves real-time risk scores through a **FastAPI** backend with **Redis** caching — and a **React 18** dashboard prototype (static demo data; not yet wired to the API).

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
    C --> D[GraphSAGE / GAT]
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

## 🏗️ Architecture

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
        RC[React 18\nDashboard]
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
| 🎨 **Dashboard** | React 18 + Vite | Interactive graph viz (Sigma.js), analytics (Recharts) |
| 🐳 **Orchestration** | Docker Compose | Full-stack containerized deployment |

</div>

---

## 🧠 Models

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
> Measured on the temporal split (numbers in [docs/eval_report.md](docs/eval_report.md), generated from saved runs): the tree baselines outperform the GraphSAGE configurations tested here, and every model collapses after the dark-market shutdown (time step 43). An inductive-generalization advantage for GNNs is not demonstrated by this repository.

---

## 🚀 Quick Start

<details>
<summary><b>📋 Prerequisites</b></summary>
<br/>

- **Docker Desktop** (for Neo4j + Redis containers)
- **Python 3.11+** with `pip`
- **Node.js 18+** with `npm`
- **Kaggle CLI** (`pip install kaggle`) with API key configured

</details>

```bash
# ─────────────────────────────────────────────────
# 1 │ Clone & Configure
# ─────────────────────────────────────────────────
git clone https://github.com/RaajitSingh1306/On-Chain-Fraud-Detection-System.git
cd On-Chain-Fraud-Detection-System
cp .env.example .env          # ← Fill in your secrets

# ─────────────────────────────────────────────────
# 2 │ Start Infrastructure
# ─────────────────────────────────────────────────
docker compose up neo4j redis -d

# ─────────────────────────────────────────────────
# 3 │ Download Elliptic Dataset
# ─────────────────────────────────────────────────
bash scripts/download_elliptic.sh

# ─────────────────────────────────────────────────
# 4 │ ETL + Feature Engineering
# ─────────────────────────────────────────────────
python src/etl/load_neo4j.py
python src/features/engineer.py
python src/features/build_pyg.py

# ─────────────────────────────────────────────────
# 5 │ Launch API + Dashboard
# ─────────────────────────────────────────────────
docker compose up fastapi dashboard -d

# ─────────────────────────────────────────────────
# 6 │ Open Dashboard  🎉
# ─────────────────────────────────────────────────
open http://localhost:3000
```

> [!TIP]
> See the full [Runbook](docs/runbook.md) for cold-start troubleshooting, batch scoring, and production deployment notes.

---

## 📂 Project Structure

```
On-Chain-Fraud-Detection-System/
│
├── 🔌 api/                         # FastAPI Serving Layer
│   ├── main.py                     #   App factory + CORS/auth middleware
│   ├── deps.py                     #   Neo4j / Redis dependency injection
│   ├── middleware/auth.py          #   API key verification guard
│   ├── models/                     #   Pydantic v2 request/response schemas
│   └── routers/                    #   /wallet, /cluster, /health endpoints
│
├── 🧠 src/                         # ML Pipeline
│   ├── etl/load_neo4j.py          #   Idempotent Elliptic → Neo4j loader
│   ├── features/                   #   Feature engineering + PyG graph builder
│   ├── models/                     #   GraphSAGE & GAT model definitions
│   └── serving/                    #   Batch scoring pipeline
│
├── 🎨 frontend/                    # React 18 Dashboard
│   └── client/                     #   Vite + Sigma.js + Recharts + Zustand
│
├── 📜 scripts/                     # Automation Scripts
│   ├── download_elliptic.sh        #   Dataset download + inflate
│   └── validate_scores.py          #   Score distribution sanity checks
│
├── 🧪 tests/                       # Test Suite
│   └── load/                       #   Locust script (no results recorded)
│
├── 📚 docs/                        # Documentation
│   ├── architecture.md             #   System design + service diagram
│   ├── runbook.md                  #   Operations guide
│   ├── data_dictionary.md          #   Node/edge property schemas
│   ├── model_card.md               #   Model card (limitations, biases)
│   └── eval_report.md              #   Evaluation metrics + analysis
│
├── 🐳 docker-compose.yml          # Service Orchestration
├── 📦 requirements.txt            # Python 3.11 dependencies
└── 📄 .env.example                # Environment variable template
```

---

## 🔌 API Reference

<div align="center">

| Method | Endpoint | Description | Cache |
|:---:|:---|:---|:---:|
| `GET` | `/wallet/{address}` | Risk score + metadata lookup | ✅ Redis |
| `GET` | `/wallet/{address}/subgraph` | 2-hop neighborhood (max 200 nodes) | ❌ |
| `GET` | `/wallet/path/find?src=...&dst=...` | Shortest path between addresses (≤10 hops) | ❌ |
| `GET` | `/cluster/list` | Top communities ranked by avg risk | ❌ |
| `GET` | `/cluster/{id}` | Community detail with top 20 wallets | ❌ |
| `POST` | `/explain/{address}` | GNNExplainer subgraph + SHAP attribution | ❌ |
| `GET` | `/health` | Liveness probe (Neo4j + Redis connectivity) | ❌ |

</div>

---

## 📊 Measured Temporal-Split Results (Steps 40–49)

From [docs/eval_report.md](docs/eval_report.md) (`scripts/eval_elliptic.py`, train ≤34 / val 35–39 / test 40–49, 165 raw features):

| Model | Test PR-AUC | F1 | Precision | Recall | Val PR-AUC | PR-AUC steps ≤42 | PR-AUC steps >42 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| LR[local] | 0.155 [0.140, 0.170] | 0.368 | 0.263 | 0.616 | 0.323 | 0.383 | 0.034 |
| RF[local] | 0.659 [0.622, 0.690] | 0.696 | 0.920 | 0.560 | 0.951 | 0.878 | 0.031 |
| XGB[local] | 0.652 [0.615, 0.685] | 0.671 | 0.925 | 0.527 | 0.956 | 0.870 | 0.042 |
| LR[all] | 0.236 [0.214, 0.266] | 0.345 | 0.271 | 0.473 | 0.563 | 0.537 | 0.056 |
| RF[all] | 0.669 [0.632, 0.699] | 0.715 | 0.914 | 0.586 | 0.957 | 0.881 | 0.047 |
| **XGB[all]** | **0.670** [0.632, 0.701] | **0.717** | 0.906 | 0.593 | 0.962 | 0.884 | 0.041 |
| GraphSAGE2L[local] (3 seeds) | 0.562 ± 0.007 | 0.552 | 0.562 | 0.543 | 0.832 | 0.786 | 0.031 |
| GraphSAGE3L[all] (3 seeds) | 0.491 ± 0.011 | 0.519 | 0.686 | 0.417 | 0.803 | 0.705 | 0.044 |

- All models collapse from **time step 43** onward (dark-market shutdown; PR-AUC drops below `0.05`).
- Tree baselines outperform the GraphSAGE configurations tested here. See [docs/eval_report.md](docs/eval_report.md) for per-step breakdowns and caveats.

---

## 📚 Documentation

| Document | Description |
|:---|:---|
| 📐 [Architecture](docs/architecture.md) | System design, service diagram, data flow |
| 📖 [Runbook](docs/runbook.md) | Cold start, batch job scheduling, troubleshooting |
| 📊 [Data Dictionary](docs/data_dictionary.md) | All node/edge properties, graph schemas |
| 🧠 [Model Card](docs/model_card.md) | Model architecture, limitations, ethical considerations |
| 📈 [Eval Report](docs/eval_report.md) | Measured test metrics, per-step PR-AUC, caveats |
| 🎬 [Demo Notes](docs/demo_notes.md) | Live demo walkthrough & talking points |

---

## 🛡️ Security & Auth

FastAPI requires an `X-API-Key` header (constant-time comparison), validates inputs with Pydantic, uses parameterised Cypher, allows CORS from `http://localhost:3000` only. There is no BFF, JWT or effective rate limiting in this repo (slowapi middleware is configured but throttled 0 of 105 test requests). 

---

## 🤝 Contributing

This is a portfolio project. If you have suggestions or find issues:

1. **Fork** the repository
2. Create a feature branch (`git checkout -b feat/amazing-improvement`)
3. Commit your changes (`git commit -m 'feat: add amazing improvement'`)
4. Push to the branch (`git push origin feat/amazing-improvement`)
5. Open a **Pull Request**

---

## 📄 License

This project is for **research and portfolio demonstration purposes only**.

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0D1117,50:4D6AF5,100:00D4AA&height=120&section=footer" width="100%" />

<br/>

Originally built as a collaborative project; this fork is my personal continuation and experiment.

</div>
