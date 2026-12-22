"""Standalone Elliptic evaluation: no Neo4j, no W&B, no parquet.

Reads the three raw Kaggle CSVs, trains LR / RF / XGBoost / GraphSAGE on a
temporal split and writes measured numbers to results/elliptic/.

Split (labeled nodes only): train 1-34, val 35-39, test 40-49.
Threshold for F1/P/R is picked on val (max F1), never on test.
f1 is the time step and is excluded from model inputs.

Usage:
  python scripts/eval_elliptic.py --raw data/raw --out results/elliptic
  python scripts/eval_elliptic.py --raw data/raw --out results/elliptic --gnn --seeds 3
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler

SHUTDOWN_STEP = 42  # last pre-shutdown step; per_step.csv shows the collapse at 43
FEATS_ALL = [f"f{i}" for i in range(2, 167)]    # f2..f166 = 165 (93 local + 72 aggregated); f1 = time step
FEATS_LOCAL = [f"f{i}" for i in range(2, 95)]   # f2..f94 = 93 local features


def load(raw):
    """Load and merge raw Elliptic features, classes, and edgelist CSVs."""
    cols = ["txId"] + [f"f{i}" for i in range(1, 167)]
    X = pd.read_csv(os.path.join(raw, "elliptic_txs_features.csv"), header=None, names=cols)
    assert X.shape[1] == 167, f"features csv has {X.shape[1]} cols, expected 167"
    classes_df = pd.read_csv(os.path.join(raw, "elliptic_txs_classes.csv"))
    classes_df.columns = ["txId", "class"]
    edges = pd.read_csv(os.path.join(raw, "elliptic_txs_edgelist.csv"))
    edges.columns = ["src", "dst"]
    df = X.merge(classes_df, on="txId", how="left")
    df["class"] = df["class"].fillna("unknown").astype(str)
    df["ts"] = df["f1"].astype(int)
    df["y"] = -1
    df.loc[df["class"] == "1", "y"] = 1   # 1 = illicit
    df.loc[df["class"] == "2", "y"] = 0   # 2 = licit
    return df, edges


def sanity(df, edges):
    """Print dataset counts and fraction of intra-timestep edges."""
    n_illicit, n_licit = int((df.y == 1).sum()), int((df.y == 0).sum())
    print(f"nodes={len(df)} edges={len(edges)} ts={df.ts.min()}-{df.ts.max()} "
          f"illicit={n_illicit} licit={n_licit} unknown={int((df.y == -1).sum())}")
    if (len(df), len(edges), n_illicit, n_licit) != (203769, 234355, 4545, 42019):
        print("WARNING: counts differ from the published Elliptic dataset "
              "(203769 / 234355 / 4545 / 42019). Check the download.")
    ts_by_tx = df.set_index("txId")["ts"]
    same_step = (ts_by_tx.reindex(edges.src).values == ts_by_tx.reindex(edges.dst).values).mean()
    print(f"edges inside one time step: {same_step:.4f}")


def best_f1_threshold(y, probs):
    """Return probability threshold that maximizes F1 on the given labels."""
    precision, recall, thresholds = precision_recall_curve(y, probs)
    f1_scores = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1_scores))]) if len(thresholds) else 0.5


def prf(y, probs, threshold):
    """Compute precision, recall, and F1 at a fixed probability threshold."""
    pred = probs >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return precision, recall, 2 * precision * recall / max(precision + recall, 1e-12)


def boot_ci(y, probs, n=500, seed=0):
    """Compute 95% bootstrap confidence interval for PR-AUC."""
    rng = np.random.default_rng(seed)
    boot_scores = []
    for _ in range(n):
        sample_idx = rng.integers(0, len(y), len(y))
        if y[sample_idx].sum() == 0:
            continue
        boot_scores.append(average_precision_score(y[sample_idx], probs[sample_idx]))
    return float(np.percentile(boot_scores, 2.5)), float(np.percentile(boot_scores, 97.5))


def score(name, p_valid, p_test, y_valid, y_test, ts_test):
    """Score validation and test predictions and print a summary row."""
    threshold = best_f1_threshold(y_valid, p_valid)
    precision, recall, f1 = prf(y_test, p_test, threshold)
    ci_low, ci_high = boot_ci(y_test, p_test)
    early_mask, late_mask = ts_test <= SHUTDOWN_STEP, ts_test > SHUTDOWN_STEP
    res = {
        "model": name,
        "val_pr_auc": float(average_precision_score(y_valid, p_valid)),
        "test_pr_auc": float(average_precision_score(y_test, p_test)),
        "test_pr_auc_ci95": [ci_low, ci_high],
        "test_roc_auc": float(roc_auc_score(y_test, p_test)),
        "thr_from_val": threshold,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1": f1,
        f"test_pr_auc_ts<={SHUTDOWN_STEP}": float(average_precision_score(y_test[early_mask], p_test[early_mask])) if y_test[early_mask].sum() else None,
        f"test_pr_auc_ts>{SHUTDOWN_STEP}": float(average_precision_score(y_test[late_mask], p_test[late_mask])) if y_test[late_mask].sum() else None,
    }
    print(f"{name:28s} PR-AUC {res['test_pr_auc']:.3f} [{ci_low:.3f},{ci_high:.3f}]  "
          f"F1 {f1:.3f} P {precision:.3f} R {recall:.3f}  (val PR-AUC {res['val_pr_auc']:.3f})")
    return res


def per_step(name, y, probs, ts, threshold):
    """Compute per-timestep PR-AUC and F1 metrics across evaluation steps."""
    rows = []
    for step in sorted(set(ts)):
        step_mask = ts == step
        n_illicit = int(y[step_mask].sum())
        _, _, f1 = prf(y[step_mask], probs[step_mask], threshold)
        avg_precision = float(average_precision_score(y[step_mask], probs[step_mask])) if n_illicit else np.nan
        rows.append({"model": name, "ts": int(step), "n": int(step_mask.sum()), "n_illicit": n_illicit, "pr_auc": avg_precision, "f1": f1})
    return rows


def run_tabular(df, out_rows, step_rows, seed):
    """Train and evaluate LR, RF, and XGBoost on local and full feature sets."""
    train_mask = (df.y >= 0) & (df.ts <= 34)
    val_mask = (df.y >= 0) & (df.ts >= 35) & (df.ts <= 39)
    test_mask = (df.y >= 0) & (df.ts >= 40)
    y_valid, y_test, ts_test = df.y[val_mask].values, df.y[test_mask].values, df.ts[test_mask].values
    print(f"split: train={int(train_mask.sum())} (illicit {int(df.y[train_mask].sum())})  "
          f"val={int(val_mask.sum())} ({int(y_valid.sum())})  test={int(test_mask.sum())} ({int(y_test.sum())})")
    from xgboost import XGBClassifier
    for fs_name, feature_cols in (("local", FEATS_LOCAL), ("all", FEATS_ALL)):
        X_train, y_train = df.loc[train_mask, feature_cols].values, df.y[train_mask].values
        X_valid, X_test = df.loc[val_mask, feature_cols].values, df.loc[test_mask, feature_cols].values
        scaler = StandardScaler().fit(X_train)
        models = {
            f"LR[{fs_name}]": (LogisticRegression(class_weight="balanced", C=0.1, max_iter=2000), True),
            f"RF[{fs_name}]": (RandomForestClassifier(n_estimators=200, class_weight="balanced", min_samples_leaf=5, n_jobs=-1, random_state=seed), False),
            f"XGB[{fs_name}]": (XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                              scale_pos_weight=float((y_train == 0).sum() / max((y_train == 1).sum(), 1)),
                                              eval_metric="aucpr", early_stopping_rounds=30, tree_method="hist", random_state=seed), False),
        }
        for name, (model, scaled) in models.items():
            X_train_fit, X_valid_fit, X_test_fit = (
                (scaler.transform(X_train), scaler.transform(X_valid), scaler.transform(X_test))
                if scaled
                else (X_train, X_valid, X_test)
            )
            if name.startswith("XGB"):
                model.fit(X_train_fit, y_train, eval_set=[(X_valid_fit, y_valid)], verbose=False)
            else:
                model.fit(X_train_fit, y_train)
            p_valid, p_test = model.predict_proba(X_valid_fit)[:, 1], model.predict_proba(X_test_fit)[:, 1]
            res = score(name, p_valid, p_test, y_valid, y_test, ts_test)
            out_rows.append(res)
            step_rows += per_step(name, y_test, p_test, ts_test, res["thr_from_val"])


def run_gnn(df, edges, out_rows, step_rows, seeds, epochs, patience, feats="all", layers=3):
    """Train and evaluate inductive GraphSAGE across multiple random seeds."""
    import torch
    import torch.nn.functional as F
    from torch_geometric.utils import subgraph
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.models.graphsage import GraphSAGE

    tx_to_idx = {tx_id: i for i, tx_id in enumerate(df.txId.values)}
    edge_index = torch.tensor(np.stack([edges.src.map(tx_to_idx).values, edges.dst.map(tx_to_idx).values]), dtype=torch.long)
    feature_cols = FEATS_LOCAL if feats == "local" else FEATS_ALL
    X = df[feature_cols].values.astype(np.float32)
    train_step_mask = (df.ts <= 34).values
    feat_mean, feat_std = X[train_step_mask].mean(0), X[train_step_mask].std(0) + 1e-6   # train-only stats
    X = torch.tensor((X - feat_mean) / feat_std)
    y = torch.tensor(df.y.values)
    ts = torch.tensor(df.ts.values)
    train_mask = (y >= 0) & (ts <= 34)
    val_mask = (y >= 0) & (ts >= 35) & (ts <= 39)
    test_mask = (y >= 0) & (ts >= 40)
    # inductive training: only time steps <= 34 exist during training (no test nodes in BatchNorm / message passing)
    sub_nodes = ts <= 34
    sub_edge_index, _ = subgraph(sub_nodes, edge_index, relabel_nodes=True, num_nodes=len(df))
    X_sub, y_sub, train_mask_sub = X[sub_nodes], y[sub_nodes], train_mask[sub_nodes]
    n_illicit, n_licit = int((y_sub[train_mask_sub] == 1).sum()), int((y_sub[train_mask_sub] == 0).sum())
    class_weights = torch.tensor([n_illicit / n_licit, 1.0])
    ts_test = ts[test_mask].numpy()
    y_valid, y_test = y[val_mask].numpy(), y[test_mask].numpy()
    for seed in range(seeds):
        torch.manual_seed(seed)
        model = GraphSAGE(in_channels=X.shape[1], hidden_channels=128, out_channels=2, num_layers=layers, dropout=0.3, aggr="mean")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
        best_val_pr_auc, best_state, epochs_without_improvement = -1.0, None, 0
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()
            loss = F.cross_entropy(model(X_sub, sub_edge_index)[train_mask_sub], y_sub[train_mask_sub], weight=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model.eval()
            with torch.no_grad():
                probs = F.softmax(model(X, edge_index), 1)[:, 1].numpy()
            val_pr_auc = average_precision_score(y_valid, probs[val_mask.numpy()])
            if val_pr_auc > best_val_pr_auc:
                best_val_pr_auc, epochs_without_improvement = val_pr_auc, 0
                best_state = {k: val.clone() for k, val in model.state_dict().items()}
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    break
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            probs = F.softmax(model(X, edge_index), 1)[:, 1].numpy()
        res = score(f"GraphSAGE{layers}L[{feats}] seed{seed}", probs[val_mask.numpy()], probs[test_mask.numpy()], y_valid, y_test, ts_test)
        res["best_epoch"] = epoch - epochs_without_improvement
        out_rows.append(res)
        step_rows += per_step(f"GraphSAGE{layers}L[{feats}] seed{seed}", y_test, probs[test_mask.numpy()], ts_test, res["thr_from_val"])


def main():
    """Parse CLI arguments, run evaluations, and save metrics.json and per_step.csv."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="results/elliptic")
    parser.add_argument("--gnn", action="store_true")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--gnn-feats", choices=["all", "local"], default="all")
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    start_time = time.time()
    df, edges = load(args.raw)
    sanity(df, edges)
    rows, steps = [], []
    run_tabular(df, rows, steps, args.seed)
    if args.gnn:
        run_gnn(df, edges, rows, steps, args.seeds, args.epochs, args.patience, args.gnn_feats, args.layers)
    with open(os.path.join(args.out, "metrics.json"), "w") as out_file:
        json.dump({"split": "train 1-34 / val 35-39 / test 40-49", "rows": rows}, out_file, indent=2)
    pd.DataFrame(steps).to_csv(os.path.join(args.out, "per_step.csv"), index=False)
    print(f"wrote {args.out}/metrics.json and per_step.csv in {time.time() - start_time:.0f}s")


if __name__ == "__main__":
    main()
