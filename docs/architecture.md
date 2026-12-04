# System Architecture

> **Compliance Disclaimer:** This system is a research and portfolio demonstration only. It is NOT a certified AML/CFT compliance tool, a regulated financial product, or a legally defensible fraud-detection system. It must not be used for regulatory reporting, enforcement decisions, or any purpose requiring compliance with financial regulations (BSA, FinCEN, EU AMLD, or equivalent). The authors disclaim all liability for any such use.

## Overview

Fraud detection on the Elliptic Bitcoin transaction graph (203,769 transactions, 234,355 edges, 49 time steps). The repo has two parts with different evidence levels:

| Part | What it is | Evidence |
|---|---|---|
| Evaluation | Temporal-split comparison of LR, RF, XGBoost and GraphSAGE on the 165 raw features (`scripts/eval_elliptic.py`) | Measured; see `docs/eval_report.md` |
| Serving | Neo4j + Redis + FastAPI scoring/lookup API | Unit-tested with a fake Neo4j/Redis (`tests/unit/test_api*.py`); smoke-tested on a live Neo4j with the full graph loaded (wallet, subgraph, path, score, cluster list, health) before any scoring. No trained checkpoint: batch scoring and `/explain` are untested end to end |
| Dashboard | React pages in `frontend/client` | UI prototype. Static placeholder data; does not call the API |

The serving model comes from `scripts/run_gnn_training.py`, a separate training path from the GraphSAGE runs in the evaluation; its own metrics are not in the eval report.

There is no BFF/JWT layer. The API is called directly with an `X-API-Key` header.

## Services

```
  React prototype (nginx :3000, static data)       curl / any HTTP client
                                                          |  X-API-Key
                                                          v
                                                 FastAPI (uvicorn :8000)
                                                    |            |
                                               Neo4j :7687    Redis :6379
```

`docker-compose.yml` defines: `neo4j` (APOC 5.26 + GDS 2.13 plugins load; verified), `redis`, `fastapi`, `dashboard`, and `batch-job` (profile `batch`). FastAPI binds to 127.0.0.1:8000.

## Data flow

1. **ETL:** Elliptic CSVs -> `src/etl/load_neo4j.py` -> Neo4j (`Transaction` nodes, `FLOWS_TO` edges). `txId` is stored as an **integer**.
2. **Features / graph:** `src/features/engineer.py` -> `features_combined.parquet`; `src/features/build_pyg.py` -> PyG `Data` (165 features, masks by time step).
3. **Training:** `scripts/run_gnn_training.py` -> `checkpoints/best_model.pt`. `scripts/save_xgb_baseline.py` -> `checkpoints/xgb_baseline.pkl` (SHAP model for `/explain`).
4. **Batch scoring:** `src/serving/score_batch.py` writes `risk_score`, `predicted_label`, `confidence`, `embedding` to Neo4j and flushes Redis.
5. **Serving:** FastAPI reads scores from Neo4j (Redis cache on `/wallet/{address}`). Only `/explain` runs the model.

## API

Ids are strings in URLs and JSON; the API converts them to integers for Neo4j. A non-numeric id returns 404.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Public liveness |
| `GET /health/detailed` | Neo4j and Redis status (API key) |
| `GET /wallet/{address}` | Stored score, label, confidence, time step, community |
| `GET /wallet/{address}/subgraph?hops=` | Up to 200 nodes, max 2 hops (needs APOC) |
| `GET /wallet/path/find?src=&dst=&max_hops=` | Shortest directed path, max 10 hops |
| `GET /cluster/list`, `GET /cluster/{id}` | Community summaries / top-risk members |
| `POST /score` | Batch lookup of stored scores (max 1000 ids) |
| `POST /explain/{address}` | GNNExplainer + SHAP on demand; 503 if model files are missing |

`/explain` runs GNNExplainer on the full graph. Its latency has not been measured.

## Design decisions

| Decision | Choice | Reason |
|---|---|---|
| Split | Train steps 1-34, val 35-39, test 40-49 | Avoids temporal leakage |
| Primary metric | PR-AUC on the illicit class | About 2% of all transactions, 10% of labelled ones, are illicit |
| GraphSAGE | Trained inductively on steps <=34 | No test nodes in message passing |
| Cache | Redis, 1 h TTL on `/wallet` | Flushed after batch scoring |

## Scale and latency

No latency or scale measurement exists in this repo. `scripts/inflate_neo4j.py` and `tests/load/locustfile.py` exist but no results are recorded. Treat "p50 <500 ms cached, p95 <5 s" as design targets.

## Security (implemented)

| Layer | Control |
|---|---|
| API | `X-API-Key` header, constant-time comparison; Pydantic and path-pattern validation |
| API | Cypher is parameterised; the only interpolated value is a validated integer path bound |
| API | CORS allows `http://localhost:3000` only |
| Container | `Dockerfile.api` runs as a non-root user |

Not implemented: JWT, TLS termination, a read-only database user. Rate limiting: slowapi middleware is configured in `api/main.py` but no limits are defined, and a check of 105 requests found none throttled, so no limit is enforced.
