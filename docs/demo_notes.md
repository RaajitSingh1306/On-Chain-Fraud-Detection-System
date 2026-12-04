# Demo Notes

What can be shown honestly, in order of evidence.

## 1. Evaluation (about 3 min) - measured
- Open `docs/eval_report.md`. Setup: temporal split (train 1-34, val 35-39, test 40-49), threshold chosen on validation, bootstrap intervals on PR-AUC.
- Read the numbers from the report, not from memory. Points to make:
  - Tree models on the raw features beat GraphSAGE on test PR-AUC.
  - Every model degrades sharply after the dark-market shutdown (time step 43); see the per-step table.
  - One GraphSAGE configuration was run, with no hyperparameter sweep, so this does not show that no GNN can win.

## 2. API (about 2 min) - needs Neo4j loaded and scored
- Start the stack per `docs/runbook.md`; open http://localhost:8000/docs (only when `ENV` is not `production`).
- Call `/wallet/{txId}`, `/wallet/{txId}/subgraph`, `/wallet/path/find`, `/cluster/list`. Ids are integer txIds.
- Say plainly: smoke-tested on a live Neo4j before scoring (no model run); latency was not measured.

## 3. Dashboard - prototype only
- `frontend/client` shows the intended UI. Its data is static and placeholder; it does not call the API. Do not present any number on those pages as a result.
- The admin pages Batch Job Manager, Feature Audit and Load Test Results are stubs.

## Close
"Research demonstration, not for regulatory use."
