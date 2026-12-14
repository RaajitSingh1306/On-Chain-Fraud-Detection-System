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
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", type=int, default=3)
    a = ap.parse_args()

    df, e = load(a.raw)
    X_raw = df[FEATS_ALL].values.astype(np.float32)
    ts_np, y_np = df.ts.values, df.y.values
    tr_np = (y_np >= 0) & (ts_np <= 34)
    va_np = (y_np >= 0) & (ts_np >= 35) & (ts_np <= 39)
    te_np = (y_np >= 0) & (ts_np >= 40)

    scaler = StandardScaler().fit(X_raw[ts_np <= 34])  # train-time-step statistics only
    X = torch.tensor(scaler.transform(X_raw), dtype=torch.float32)
    y, ts = torch.tensor(y_np), torch.tensor(ts_np)
    idx = {t: i for i, t in enumerate(df.txId.values)}
    ei = torch.tensor(np.stack([e.src.map(idx).values, e.dst.map(idx).values]), dtype=torch.long)

    tr, va, te = map(torch.tensor, (tr_np, va_np, te_np))
    sub_nodes = ts <= 34
    sub_ei, _ = subgraph(sub_nodes, ei, relabel_nodes=True, num_nodes=len(df))
    Xs, ys, trs = X[sub_nodes], y[sub_nodes], tr[sub_nodes]
    w = torch.tensor([float((ys[trs] == 1).sum()) / float((ys[trs] == 0).sum()), 1.0])

    torch.manual_seed(a.seed)
    model = GraphSAGE(in_channels=X.shape[1], hidden_channels=128, out_channels=2,
                      num_layers=a.layers, dropout=0.3, aggr="mean")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    yv, yt = y_np[va_np], y_np[te_np]
    best, best_state, bad, best_ep = -1.0, None, 0, 0
    for ep in range(1, a.epochs + 1):
        model.train(); opt.zero_grad()
        loss = F.cross_entropy(model(Xs, sub_ei)[trs], ys[trs], weight=w)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            p = F.softmax(model(X, ei), 1)[:, 1].numpy()
        ap_v = average_precision_score(yv, p[va_np])
        if ap_v > best:
            best, bad, best_ep = ap_v, 0, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
        if ep % 10 == 0:
            print(f"epoch {ep} loss {loss.item():.4f} val PR-AUC {ap_v:.4f}", flush=True)
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        p = F.softmax(model(X, ei), 1)[:, 1].numpy()
    thr = best_f1_threshold(yv, p[va_np])
    pr, rc, f1 = prf(yt, p[te_np], thr)
    gnn = {"val_pr_auc": float(best), "test_pr_auc": float(average_precision_score(yt, p[te_np])),
           "threshold_from_val": thr, "test_precision": pr, "test_recall": rc, "test_f1": f1,
           "best_epoch": best_ep}

    xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                        scale_pos_weight=float((y_np[tr_np] == 0).sum() / max((y_np[tr_np] == 1).sum(), 1)),
                        eval_metric="aucpr", n_jobs=-1, random_state=42, tree_method="hist")
    Xn = X.numpy()
    xgb.fit(Xn[tr_np], y_np[tr_np])
    px = xgb.predict_proba(Xn[te_np])[:, 1]
    xgb_m = {"test_pr_auc": float(average_precision_score(yt, px))}

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/best_model.pt")
    joblib.dump(scaler, "checkpoints/scaler.pkl")
    joblib.dump(xgb, "checkpoints/xgb_baseline.pkl")
    cfg_path = "checkpoints/model_config.json"
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    cfg.update({"model_type": "GraphSAGE", "in_channels": int(X.shape[1]), "hidden_channels": 128,
                "out_channels": 2, "num_layers": a.layers, "dropout": 0.3, "aggr": "mean",
                "feature_columns": FEATS_ALL, "decision_threshold": thr,
                "_note": "Trained by scripts/run_gnn_training.py (inductive, steps<=34, train-only scaler). "
                         "Metrics: results/serving_checkpoints.json"})
    json.dump(cfg, open(cfg_path, "w"), indent=2)
    json.dump({"split": "train 1-34 / val 35-39 / test 40-49", "seed": a.seed,
               "graphsage": gnn, "xgb_baseline": xgb_m}, open("results/serving_checkpoints.json", "w"), indent=2)
    print(json.dumps({"graphsage": gnn, "xgb_baseline": xgb_m}, indent=2))


if __name__ == "__main__":
    main()
