# Operations Runbook

> **Compliance Disclaimer:** This system is a research and portfolio demonstration only. It is NOT a certified AML/CFT compliance tool, a regulated financial product, or a legally defensible fraud-detection system. It must not be used for regulatory reporting, enforcement decisions, or any purpose requiring compliance with financial regulations (BSA, FinCEN, EU AMLD, or equivalent). The authors disclaim all liability for any such use.

Status: the commands below are the intended path. The API was smoke-tested on a live Neo4j (host uvicorn, Redis container) after the ETL step. Training, batch scoring, `/explain` and the Docker `fastapi` image have not been run.

## Cold start

```bash
# 1. Configure
cp .env.example .env
# fill NEO4J_PASSWORD, REDIS_PASSWORD, API_KEY; a random value:
python -c "import secrets; print(secrets.token_hex(32))"

# 2. Infrastructure
docker compose up neo4j redis -d

# 3. Dataset (Kaggle credentials required)
bash scripts/download_elliptic.sh          # Windows: scripts/download_elliptic.ps1

# 4. ETL (host scripts reach Neo4j on localhost)
export NEO4J_URI=bolt://localhost:7687     # PowerShell: $env:NEO4J_URI="bolt://localhost:7687"
# the loader reads data/raw/elliptic_txs_*.csv; copy the CSVs up if they are in a subfolder
python src/etl/load_neo4j.py
python src/features/engineer.py
python src/features/build_pyg.py

# 5. Train and save model files
python scripts/run_gnn_training.py --no-wandb   # -> checkpoints/best_model.pt
python scripts/save_xgb_baseline.py        # -> checkpoints/xgb_baseline.pkl (for /explain)
# checkpoints/model_config.json must match the trained architecture (in_channels 165)

# 6. Score every node into Neo4j
docker compose --profile batch run --rm batch-job

# 7. API
docker compose up fastapi -d
curl -H "X-API-Key: <API_KEY>" http://localhost:8000/wallet/<txId>
```

The dashboard (`docker compose up dashboard -d`, http://localhost:3000) is a UI prototype with static data. It does not read the API.

## Tests

```bash
python -m pytest tests -q        # API tests use a fake Neo4j/Redis; no services needed
```

## Batch job

Scores all nodes and writes `risk_score`, `predicted_label`, `confidence`, `embedding` to Neo4j, then flushes Redis.

```bash
docker compose --profile batch run --rm batch-job
python scripts/validate_scores.py
```

## Service management

| Service | Start | Stop | Logs |
|---|---|---|---|
| Neo4j + Redis | `docker compose up neo4j redis -d` | `docker compose stop neo4j redis` | `docker compose logs neo4j` |
| FastAPI | `docker compose up fastapi -d` | `docker compose stop fastapi` | `docker compose logs fastapi` |
| Dashboard | `docker compose up dashboard -d` | `docker compose stop dashboard` | `docker compose logs dashboard` |
| Batch job | `docker compose --profile batch run --rm batch-job` | exits on completion | stdout |

## Redis cache

| Endpoint | Cached | TTL |
|---|---|---|
| `/wallet/{address}` | yes (key prefix `v2:score:`) | 3600 s |
| subgraph, path, cluster, score, explain | no | - |

Flush manually: `docker compose exec redis redis-cli -a $REDIS_PASSWORD FLUSHDB`.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| 401 | Missing/wrong `X-API-Key` | Send the `API_KEY` from `.env` |
| 404 "Address not found" | Id is not an integer txId, or not loaded | txIds are integers; check `MATCH (t:Transaction {txId: 123}) RETURN t` (integer, not a quoted string) |
| Scores all null / "unknown" | Batch job not run | Run the batch job |
| 503 on `/explain` | Model files missing | Create `best_model.pt` and `xgb_baseline.pkl` (steps 5) |
| Subgraph 500 | APOC plugin not loaded | Check `NEO4J_PLUGINS` in `docker-compose.yml` |
| Stale scores | Cache not flushed | Flush Redis or re-run the batch job |

## Load testing

`tests/load/locustfile.py` exists. `SAMPLE_ADDRESSES` in it are placeholders; replace them with real txIds before running. No results are recorded in this repo.

```bash
locust -f tests/load/locustfile.py --host http://localhost:8000 --users 50 --spawn-rate 5 --run-time 120s --headless
```
