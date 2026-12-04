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
    cols = ["txId"] + [f"f{i}" for i in range(1, 167)]
    X = pd.read_csv(os.path.join(raw, "elliptic_txs_features.csv"), header=None, names=cols)
    assert X.shape[1] == 167, f"features csv has {X.shape[1]} cols, expected 167"
    y = pd.read_csv(os.path.join(raw, "elliptic_txs_classes.csv"))
    y.columns = ["txId", "class"]
    e = pd.read_csv(os.path.join(raw, "elliptic_txs_edgelist.csv"))
    e.columns = ["src", "dst"]
    df = X.merge(y, on="txId", how="left")
    df["class"] = df["class"].fillna("unknown").astype(str)
    df["ts"] = df["f1"].astype(int)
    df["y"] = -1
    df.loc[df["class"] == "1", "y"] = 1   # 1 = illicit
    df.loc[df["class"] == "2", "y"] = 0   # 2 = licit
    return df, e


def sanity(df, e):
    n_ill, n_lic = int((df.y == 1).sum()), int((df.y == 0).sum())
    print(f"nodes={len(df)} edges={len(e)} ts={df.ts.min()}-{df.ts.max()} "
          f"illicit={n_ill} licit={n_lic} unknown={int((df.y == -1).sum())}")
    if (len(df), len(e), n_ill, n_lic) != (203769, 234355, 4545, 42019):
        print("WARNING: counts differ from the published Elliptic dataset "
              "(203769 / 234355 / 4545 / 42019). Check the download.")
    ts = df.set_index("txId")["ts"]
    same = (ts.reindex(e.src).values == ts.reindex(e.dst).values).mean()
    print(f"edges inside one time step: {same:.4f}")


def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    return float(th[int(np.argmax(f1))]) if len(th) else 0.5


def prf(y, p, thr):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    return pr, rc, 2 * pr * rc / max(pr + rc, 1e-12)


def boot_ci(y, p, n=500, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        v.append(average_precision_score(y[i], p[i]))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def score(name, p_val, p_test, yv, yt, ts_test):
    thr = best_f1_threshold(yv, p_val)
    pr, rc, f1 = prf(yt, p_test, thr)
    lo, hi = boot_ci(yt, p_test)
    early, late = ts_test <= SHUTDOWN_STEP, ts_test > SHUTDOWN_STEP
    r = {
        "model": name,
        "val_pr_auc": float(average_precision_score(yv, p_val)),
        "test_pr_auc": float(average_precision_score(yt, p_test)),
        "test_pr_auc_ci95": [lo, hi],
        "test_roc_auc": float(roc_auc_score(yt, p_test)),
        "thr_from_val": thr, "test_precision": pr, "test_recall": rc, "test_f1": f1,
        f"test_pr_auc_ts<={SHUTDOWN_STEP}": float(average_precision_score(yt[early], p_test[early])) if yt[early].sum() else None,
        f"test_pr_auc_ts>{SHUTDOWN_STEP}": float(average_precision_score(yt[late], p_test[late])) if yt[late].sum() else None,
    }
    print(f"{name:28s} PR-AUC {r['test_pr_auc']:.3f} [{lo:.3f},{hi:.3f}]  "
          f"F1 {f1:.3f} P {pr:.3f} R {rc:.3f}  (val PR-AUC {r['val_pr_auc']:.3f})")
    return r


def per_step(name, y, p, ts, thr):
    rows = []
    for t in sorted(set(ts)):
        m = ts == t
        n_ill = int(y[m].sum())
        _, _, f1 = prf(y[m], p[m], thr)
        ap = float(average_precision_score(y[m], p[m])) if n_ill else np.nan
        rows.append({"model": name, "ts": int(t), "n": int(m.sum()), "n_illicit": n_ill, "pr_auc": ap, "f1": f1})
    return rows


def run_tabular(df, out_rows, step_rows, seed):
    tr = (df.y >= 0) & (df.ts <= 34)
    va = (df.y >= 0) & (df.ts >= 35) & (df.ts <= 39)
    te = (df.y >= 0) & (df.ts >= 40)
    yv, yt, ts_t = df.y[va].values, df.y[te].values, df.ts[te].values
    print(f"split: train={int(tr.sum())} (illicit {int(df.y[tr].sum())})  "
          f"val={int(va.sum())} ({int(yv.sum())})  test={int(te.sum())} ({int(yt.sum())})")
    from xgboost import XGBClassifier
    for fs_name, fs in (("local", FEATS_LOCAL), ("all", FEATS_ALL)):
        Xtr, ytr = df.loc[tr, fs].values, df.y[tr].values
        Xva, Xte = df.loc[va, fs].values, df.loc[te, fs].values
        sc = StandardScaler().fit(Xtr)
        models = {
            f"LR[{fs_name}]": (LogisticRegression(class_weight="balanced", C=0.1, max_iter=2000), True),
            f"RF[{fs_name}]": (RandomForestClassifier(n_estimators=200, class_weight="balanced", min_samples_leaf=5, n_jobs=-1, random_state=seed), False),
            f"XGB[{fs_name}]": (XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                              scale_pos_weight=float((ytr == 0).sum() / max((ytr == 1).sum(), 1)),
                                              eval_metric="aucpr", early_stopping_rounds=30, tree_method="hist", random_state=seed), False),
        }
        for name, (m, scaled) in models.items():
            a, b, c = (sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)) if scaled else (Xtr, Xva, Xte)
            if name.startswith("XGB"):
                m.fit(a, ytr, eval_set=[(b, yv)], verbose=False)
            else:
                m.fit(a, ytr)
            pv, pt = m.predict_proba(b)[:, 1], m.predict_proba(c)[:, 1]
            r = score(name, pv, pt, yv, yt, ts_t)
            out_rows.append(r)
            step_rows += per_step(name, yt, pt, ts_t, r["thr_from_val"])


def run_gnn(df, e, out_rows, step_rows, seeds, epochs, patience, feats="all", layers=3):
    import torch
    import torch.nn.functional as F
    from torch_geometric.utils import subgraph
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.models.graphsage import GraphSAGE

    idx = {t: i for i, t in enumerate(df.txId.values)}
    ei = torch.tensor(np.stack([e.src.map(idx).values, e.dst.map(idx).values]), dtype=torch.long)
    fs = FEATS_LOCAL if feats == "local" else FEATS_ALL
    X = df[fs].values.astype(np.float32)
    mu, sd = X[(df.ts <= 34).values].mean(0), X[(df.ts <= 34).values].std(0) + 1e-6   # train-only stats
    X = torch.tensor((X - mu) / sd)
    y = torch.tensor(df.y.values)
    ts = torch.tensor(df.ts.values)
    tr = (y >= 0) & (ts <= 34)
    va = (y >= 0) & (ts >= 35) & (ts <= 39)
    te = (y >= 0) & (ts >= 40)
    # inductive training: only time steps <= 34 exist during training (no test nodes in BatchNorm / message passing)
    sub_nodes = ts <= 34
    sub_ei, _ = subgraph(sub_nodes, ei, relabel_nodes=True, num_nodes=len(df))
    Xs, ys, trs = X[sub_nodes], y[sub_nodes], tr[sub_nodes]
    n_il, n_li = int((ys[trs] == 1).sum()), int((ys[trs] == 0).sum())
    w = torch.tensor([n_il / n_li, 1.0])
    ts_te = ts[te].numpy()
    yv, yt = y[va].numpy(), y[te].numpy()
    for seed in range(seeds):
        torch.manual_seed(seed)
        model = GraphSAGE(in_channels=X.shape[1], hidden_channels=128, out_channels=2, num_layers=layers, dropout=0.3, aggr="mean")
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
        best, best_state, bad = -1.0, None, 0
        for ep in range(1, epochs + 1):
            model.train(); opt.zero_grad()
            loss = F.cross_entropy(model(Xs, sub_ei)[trs], ys[trs], weight=w)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            model.eval()
            with torch.no_grad():
                p = F.softmax(model(X, ei), 1)[:, 1].numpy()
            ap = average_precision_score(yv, p[va.numpy()])
            if ap > best:
                best, bad = ap, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        model.load_state_dict(best_state); model.eval()
        with torch.no_grad():
            p = F.softmax(model(X, ei), 1)[:, 1].numpy()
        r = score(f"GraphSAGE{layers}L[{feats}] seed{seed}", p[va.numpy()], p[te.numpy()], yv, yt, ts_te)
        r["best_epoch"] = ep - bad
        out_rows.append(r)
        step_rows += per_step(f"GraphSAGE{layers}L[{feats}] seed{seed}", yt, p[te.numpy()], ts_te, r["thr_from_val"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="results/elliptic")
    ap.add_argument("--gnn", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--gnn-feats", choices=["all", "local"], default="all")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    df, e = load(a.raw)
    sanity(df, e)
    rows, steps = [], []
    run_tabular(df, rows, steps, a.seed)
    if a.gnn:
        run_gnn(df, e, rows, steps, a.seeds, a.epochs, a.patience, a.gnn_feats, a.layers)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump({"split": "train 1-34 / val 35-39 / test 40-49", "rows": rows}, f, indent=2)
    pd.DataFrame(steps).to_csv(os.path.join(a.out, "per_step.csv"), index=False)
    print(f"wrote {a.out}/metrics.json and per_step.csv in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
