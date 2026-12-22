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
    """Fit XGBoost on train-split raw features and save checkpoints/xgb_baseline.pkl."""
    data = load_pyg_data()
    train_mask = data.train_mask & (data.y >= 0)
    x_train = data.x[train_mask].numpy()
    y_train = data.y[train_mask].numpy()
    n_pos = max(1, int((y_train == 1).sum()))
    n_neg = int((y_train == 0).sum())
    xgb_model = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=n_neg / n_pos, eval_metric="aucpr",
        n_jobs=-1, random_state=42,
    )
    xgb_model.fit(x_train, y_train)
    os.makedirs("checkpoints", exist_ok=True)
    joblib.dump(xgb_model, "checkpoints/xgb_baseline.pkl")
    print("saved checkpoints/xgb_baseline.pkl  train rows:", len(y_train), " illicit:", n_pos)


if __name__ == "__main__":
    main()
