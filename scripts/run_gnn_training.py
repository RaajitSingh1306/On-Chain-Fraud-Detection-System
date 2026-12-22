"""Train the serving checkpoints from the raw Elliptic CSVs (no Neo4j, no parquet).

Uses the SAME protocol as scripts/eval_elliptic.py: inductive GraphSAGE on the
subgraph of time steps <= 34, train-only StandardScaler, early stopping on validation
PR-AUC, decision threshold picked on validation. Writes:

  checkpoints/best_model.pt        GraphSAGE weights (3 layers, 165 raw features f2..f166)
  checkpoints/scaler.pkl           train-only StandardScaler (applied at serving time)
  checkpoints/xgb_baseline.pkl     XGBoost on the same scaled features (SHAP baseline)
  checkpoints/model_config.json    architecture + validation-chosen threshold
  results/serving_checkpoints.json measured val/test metrics of these exact checkpoints

  python scripts/run_gnn_training.py --raw data/raw
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch_geometric.utils import subgraph
from xgboost import XGBClassifier

from eval_elliptic import FEATS_ALL, best_f1_threshold, load, prf
from src.models.graphsage import GraphSAGE


def main():
    """Train GraphSAGE and XGBoost serving checkpoints and record evaluation metrics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layers", type=int, default=3)
    args = parser.parse_args()

    df, edges = load(args.raw)
    X_raw = df[FEATS_ALL].values.astype(np.float32)
    ts_np, y_np = df.ts.values, df.y.values
    train_mask_np = (y_np >= 0) & (ts_np <= 34)
    val_mask_np = (y_np >= 0) & (ts_np >= 35) & (ts_np <= 39)
    test_mask_np = (y_np >= 0) & (ts_np >= 40)

    scaler = StandardScaler().fit(X_raw[ts_np <= 34])  # train-time-step statistics only
    X = torch.tensor(scaler.transform(X_raw), dtype=torch.float32)
    y, ts = torch.tensor(y_np), torch.tensor(ts_np)
    tx_to_idx = {tx_id: i for i, tx_id in enumerate(df.txId.values)}
    edge_index = torch.tensor(np.stack([edges.src.map(tx_to_idx).values, edges.dst.map(tx_to_idx).values]), dtype=torch.long)

    train_mask, _val_mask, _test_mask = map(torch.tensor, (train_mask_np, val_mask_np, test_mask_np))
    sub_nodes = ts <= 34
    sub_edge_index, _ = subgraph(sub_nodes, edge_index, relabel_nodes=True, num_nodes=len(df))
    X_sub, y_sub, train_mask_sub = X[sub_nodes], y[sub_nodes], train_mask[sub_nodes]
    class_weights = torch.tensor([float((y_sub[train_mask_sub] == 1).sum()) / float((y_sub[train_mask_sub] == 0).sum()), 1.0])

    torch.manual_seed(args.seed)
    model = GraphSAGE(in_channels=X.shape[1], hidden_channels=128, out_channels=2,
                      num_layers=args.layers, dropout=0.3, aggr="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    y_valid, y_test = y_np[val_mask_np], y_np[test_mask_np]
    best_val_pr_auc, best_state, epochs_without_improvement, best_epoch = -1.0, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(X_sub, sub_edge_index)[train_mask_sub], y_sub[train_mask_sub], weight=class_weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            probs = F.softmax(model(X, edge_index), 1)[:, 1].numpy()
        val_pr_auc = average_precision_score(y_valid, probs[val_mask_np])
        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc, epochs_without_improvement, best_epoch = val_pr_auc, 0, epoch
            best_state = {k: val.clone() for k, val in model.state_dict().items()}
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break
        if epoch % 10 == 0:
            print(f"epoch {epoch} loss {loss.item():.4f} val PR-AUC {val_pr_auc:.4f}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(X, edge_index), 1)[:, 1].numpy()
    threshold = best_f1_threshold(y_valid, probs[val_mask_np])
    precision, recall, f1 = prf(y_test, probs[test_mask_np], threshold)
    gnn_metrics = {
        "val_pr_auc": float(best_val_pr_auc),
        "test_pr_auc": float(average_precision_score(y_test, probs[test_mask_np])),
        "threshold_from_val": threshold,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1": f1,
        "best_epoch": best_epoch,
    }

    xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                        scale_pos_weight=float((y_np[train_mask_np] == 0).sum() / max((y_np[train_mask_np] == 1).sum(), 1)),
                        eval_metric="aucpr", n_jobs=-1, random_state=42, tree_method="hist")
    X_np = X.numpy()
    xgb.fit(X_np[train_mask_np], y_np[train_mask_np])
    xgb_probs = xgb.predict_proba(X_np[test_mask_np])[:, 1]
    xgb_metrics = {"test_pr_auc": float(average_precision_score(y_test, xgb_probs))}

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/best_model.pt")
    joblib.dump(scaler, "checkpoints/scaler.pkl")
    joblib.dump(xgb, "checkpoints/xgb_baseline.pkl")
    config_path = "checkpoints/model_config.json"
    config = json.load(open(config_path)) if os.path.exists(config_path) else {}
    config.update({"model_type": "GraphSAGE", "in_channels": int(X.shape[1]), "hidden_channels": 128,
                   "out_channels": 2, "num_layers": args.layers, "dropout": 0.3, "aggr": "mean",
                   "feature_columns": FEATS_ALL, "decision_threshold": threshold,
                   "_note": "Trained by scripts/run_gnn_training.py (inductive, steps<=34, train-only scaler). "
                            "Metrics: results/serving_checkpoints.json"})
    json.dump(config, open(config_path, "w"), indent=2)
    json.dump({"split": "train 1-34 / val 35-39 / test 40-49", "seed": args.seed,
               "graphsage": gnn_metrics, "xgb_baseline": xgb_metrics}, open("results/serving_checkpoints.json", "w"), indent=2)
    print(json.dumps({"graphsage": gnn_metrics, "xgb_baseline": xgb_metrics}, indent=2))


if __name__ == "__main__":
    main()
