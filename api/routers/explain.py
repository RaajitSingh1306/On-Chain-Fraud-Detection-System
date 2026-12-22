"""FastAPI endpoint for on-demand GNNExplainer + SHAP transaction explanations."""

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, Path
from typing import Annotated

try:
    from neo4j import AsyncDriver
except ImportError:
    AsyncDriver = type("AsyncDriver", (), {})

import torch
import time
import os
import joblib

try:
    from api.deps import get_neo4j_driver
    from api.middleware.auth import verify_api_key
    from api.models.responses import ExplainResponse
except ImportError:

    async def get_neo4j_driver(): yield None
    async def verify_api_key(): pass

    from pydantic import BaseModel
    class ExplainResponse(BaseModel):
        pass

from src.explain.gnn_explainer import build_gnn_explainer, explain_node
from src.explain.shap_explainer import build_kernel_explainer, compute_shap_for_node
from src.explain.rationale import generate_rationale
from src.features.build_pyg import load_pyg_data, FEATURE_COLS
from src.serving.score_batch import load_model_from_config
from api.txid import require_tx_id

router = APIRouter(dependencies=[Depends(verify_api_key)])

_model = None
_data = None
_gnn_explainer = None
_shap_tree_explainer = None
_txid_to_idx: dict = {}

import asyncio
_load_lock = asyncio.Lock()
_model_version = "GNNExplainer (PyG) + SHAP TreeExplainer (XGBoost)"

async def _lazy_load():
    global _model, _data, _gnn_explainer, _shap_tree_explainer, _txid_to_idx, _model_version
    if _model is not None:
        return
    async with _load_lock:
        if _model is not None:
            return
        import pandas as pd

        checkpoint_path = os.environ.get("MODEL_CHECKPOINT", "checkpoints/best_model.pt")
        config_path = os.environ.get("MODEL_CONFIG", "checkpoints/model_config.json")

        _model, config = load_model_from_config(checkpoint_path, config_path)
        _model_version = f"{_model_version} (Model: {config.get('model_type', 'unknown')})"

        _data = load_pyg_data()
        df = pd.read_parquet("data/processed/features_combined.parquet", columns=["txId"])

        _txid_to_idx = {str(txid): i for i, txid in enumerate(df["txId"])}
        _gnn_explainer = build_gnn_explainer(_model)

        try:
            xgb = joblib.load("checkpoints/xgb_baseline.pkl")
            import shap
            _shap_tree_explainer = shap.TreeExplainer(xgb)
        except FileNotFoundError:
            _shap_tree_explainer = None

AddressParam = Annotated[
    str,
    Path(pattern=r'^[a-zA-Z0-9_\-]{1,100}$', description="Transaction address")
]

@router.post("/{address}", response_model=ExplainResponse)
async def explain_address(address: AddressParam, driver: AsyncDriver = Depends(get_neo4j_driver)):
    """
    On-demand GNNExplainer + SHAP for a single address.
    Expected latency: 5–15s. Always includes latency_warning in response.
    NOT cached — instance-specific.
    """
    tx_id = require_tx_id(address)
    try:
        await _lazy_load()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"Model artifacts missing: {e}")
    if _shap_tree_explainer is None:
        raise HTTPException(
            status_code=503,
            detail="checkpoints/xgb_baseline.pkl missing; run scripts/save_xgb_baseline.py",
        )

    if address not in _txid_to_idx:
        raise HTTPException(status_code=404, detail=f"Address not found: {address}")

    node_idx = _txid_to_idx[address]
    t_start = time.time()

    # GNNExplainer is CPU-heavy: run it off the event loop, on the k-hop subgraph only
    gnn_result = await asyncio.to_thread(explain_node, _gnn_explainer, _data, node_idx)
    subset = gnn_result["subset"]
    sub_edge_index = gnn_result["sub_edge_index"]

    import numpy as np
    x_node = _data.x[node_idx].numpy().reshape(1, -1)

    if _shap_tree_explainer is not None:

        x_node_xgb = x_node
        shap_features = compute_shap_for_node(
            _shap_tree_explainer,
            x_node_xgb,
            feature_names=FEATURE_COLS,
            top_k=10,
        )
    else:
        shap_features = []

    neighbors = []
    if driver is not None:
        async with driver.session() as session:
            result = await session.run(
                """
                MATCH (t:Transaction {txId: $address})-[:FLOWS_TO]-(neighbor)
                RETURN neighbor.txId AS neighbor_id,
                       neighbor.predicted_label AS label
                LIMIT 10
                """,
                address=tx_id
            )
            neighbors = [
                {"neighbor_id": str(record["neighbor_id"]), "label": record["label"]}
                async for record in result
            ]

    edge_mask_top = []
    edge_mask_full = gnn_result["edge_mask"]
    for neighbor in neighbors[:3]:
        importance = 0.0
        neighbor_idx = _txid_to_idx.get(neighbor["neighbor_id"])
        if neighbor_idx is not None:
            loc = (subset == neighbor_idx).nonzero(as_tuple=True)[0]
            center_idx = gnn_result["center"]
            mask = torch.zeros(sub_edge_index.size(1), dtype=torch.bool)
            if len(loc):
                neighbor_loc = int(loc[0])
                mask = ((sub_edge_index[0] == center_idx) & (sub_edge_index[1] == neighbor_loc)) | (
                    (sub_edge_index[1] == center_idx) & (sub_edge_index[0] == neighbor_loc)
                )
            if bool(mask.any()):
                importance = float(edge_mask_full[mask].max())
        edge_mask_top.append((neighbor["neighbor_id"], importance, neighbor.get("label") or "unknown"))

    import torch.nn.functional as F
    with torch.no_grad():
        logits = _model(_data.x[subset], sub_edge_index)
        probs  = F.softmax(logits[gnn_result["center"]], dim=0)
    predicted_label = "illicit" if probs[1] > 0.5 else "licit"

    rationale = generate_rationale(shap_features, edge_mask_top, predicted_label)

    elapsed = time.time() - t_start

    return {
        "address": address,
        "shap_top_features": shap_features,
        "subgraph_explanation": {
            "important_nodes": [
                {"node_id": address, "importance_score": 1.0}  
            ],
            "important_edges": [
                {"src": address, "dst": nid, "importance_score": imp}
                for nid, imp, _lbl in edge_mask_top
            ],
        },
        "rationale": rationale,
        "explanation_model": _model_version,
        "latency_warning": (
            f"Explanation generated in {elapsed:.1f}s. "
            "GNNExplainer is computationally intensive; 5–15s is expected."
        ),
    }
