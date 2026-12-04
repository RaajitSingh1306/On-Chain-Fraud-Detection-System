"""Train the XGBoost baseline that /explain/{address} uses for SHAP.

Writes checkpoints/xgb_baseline.pkl. Same split as the evaluation: labelled
transactions in time steps 1-34, the 165 raw features.

  python scripts/save_xgb_baseline.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
from xgboost import XGBClassifier

from src.features.build_pyg import load_pyg_data


def main():
    data = load_pyg_data()
    m = data.train_mask & (data.y >= 0)
    x = data.x[m].numpy()
    y = data.y[m].numpy()
    pos = max(1, int((y == 1).sum()))
    neg = int((y == 0).sum())
    clf = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=neg / pos, eval_metric="aucpr",
        n_jobs=-1, random_state=42,
    )
    clf.fit(x, y)
    os.makedirs("checkpoints", exist_ok=True)
    joblib.dump(clf, "checkpoints/xgb_baseline.pkl")
    print("saved checkpoints/xgb_baseline.pkl  train rows:", len(y), " illicit:", pos)


if __name__ == "__main__":
    main()
