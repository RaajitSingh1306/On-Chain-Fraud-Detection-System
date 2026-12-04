# Model Card

## Model Details
- **Name:** GraphSAGE Fraud Classifier
- **Version:** 1.0 (see `checkpoints/model_config.json` for exact config)
- **Type:** Node classification GNN (inductive)
- **Framework:** PyTorch Geometric
- **Training data:** Elliptic Bitcoin Transaction Dataset (time steps 1–34, labeled only)

## Intended Use
- Portfolio / research demonstration of GNN-based fraud detection
- NOT intended for: regulatory use, enforcement, financial compliance decisions

## Performance

Measured on the temporal split (train 1-34, val 35-39, test 40-49); details and caveats in `docs/eval_report.md`.

| Model | Val PR-AUC | Test PR-AUC | Test F1 |
|---|---|---|---|
| GraphSAGE3L[all] (mean of 3 seeds) | 0.803 | 0.491 | 0.519 |
| GraphSAGE2L[local] (mean of 3 seeds) | 0.832 | 0.562 | 0.552 |

No trained checkpoint is committed; `checkpoints/model_config.json` records the architecture only.

## Known Limitations
1. **Temporal degradation:** per-step PR-AUC of the tree baselines falls below 0.5 at time step 43 (see `docs/eval_report.md`). Models trained on steps 1-34 do not hold up after the shutdown.
2. **High-volume exchange false positives:** Exchanges resemble mixers structurally (high `tx_freq`, `burst_score`) — common FP source.
3. **Unknown node boundary effects:** Nodes neighboring many unknown-class nodes have noisier neighborhood aggregation.
4. **SHAP approximation:** KernelExplainer SHAP does not capture message-passing structure — explanations are feature-attribution approximations only.
5. **Inductive vs static:** GraphSAGE generalizes to new nodes; however, Elliptic txIds are anonymized — real-world inference requires careful re-mapping.

## Explainability
- **GNNExplainer:** per-node feature and edge importance (1–5s per node).
- **SHAP TreeExplainer (XGBoost):** exact feature attribution for tabular baseline.
- **SHAP KernelExplainer (GNN):** approximate, treats GNN as black box.

## Ethical Considerations
- System labels transactions as "illicit" based on training patterns only.
- False positives could incorrectly flag legitimate high-volume activity.
- System should NOT be used for enforcement without human review.
- All txIds are anonymized hashes — no personally identifiable information.

## Training Details
See `checkpoints/model_config.json` for the architecture settings (no experiment-tracking run is recorded).

---

> **Compliance Disclaimer:** This system is a research and portfolio demonstration only. It is NOT a certified AML/CFT compliance tool, a regulated financial product, or a legally defensible fraud-detection system. It must not be used for regulatory reporting, enforcement decisions, or any purpose requiring compliance with financial regulations (BSA, FinCEN, EU AMLD, or equivalent). The authors disclaim all liability for any such use.
