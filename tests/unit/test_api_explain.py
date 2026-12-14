"""/explain/{address} with a tiny random model, tiny XGBoost and a fake driver.

Checks the endpoint wiring (id types, edge importances, response schema), not
model quality.
"""
import os
import sys

os.environ.setdefault("API_KEY", "k")
os.environ.setdefault("NEO4J_PASSWORD", "x")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest
import shap
import torch
from fastapi.testclient import TestClient
from torch_geometric.data import Data
from xgboost import XGBClassifier

import api.routers.explain as ex
from api.deps import get_neo4j_driver
from api.main import app
from src.explain.gnn_explainer import build_gnn_explainer
from src.models.graphsage import GraphSAGE

N, F = 8, 6
H = {"X-API-Key": "k"}


class Rec(dict):
    def data(self):
        return dict(self)


class Result:
    def __init__(self, recs):
        self.recs = recs

    def __aiter__(self):
        async def gen():
            for r in self.recs:
                yield r
        return gen()


class Session:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def run(self, q, **p):
        i = p["address"] - 100  # int parameter, as Neo4j requires
        assert 0 <= i < N
        return Result([Rec(neighbor_id=100 + (i + 1) % N, label="illicit"),
                       Rec(neighbor_id=100 + (i - 1) % N, label=None)])


class Driver:
    def session(self):
        return Session()


@pytest.fixture()
def client(monkeypatch):
    torch.manual_seed(0)
    x = torch.randn(N, F)
    src = list(range(N)) + [(i + 1) % N for i in range(N)]
    dst = [(i + 1) % N for i in range(N)] + list(range(N))
    data = Data(x=x, edge_index=torch.tensor([src, dst], dtype=torch.long))
    model = GraphSAGE(F, hidden_channels=8, out_channels=2, num_layers=2).eval()
    xgb = XGBClassifier(n_estimators=5, max_depth=2).fit(x.numpy(), [0, 1] * (N // 2))
    monkeypatch.setattr(ex, "_model", model)
    monkeypatch.setattr(ex, "_data", data)
    monkeypatch.setattr(ex, "_gnn_explainer", build_gnn_explainer(model))
    monkeypatch.setattr(ex, "_shap_tree_explainer", shap.TreeExplainer(xgb))
    monkeypatch.setattr(ex, "_txid_to_idx", {str(100 + i): i for i in range(N)})
    monkeypatch.setattr(ex, "FEATURE_COLS", [f"f{i}" for i in range(2, 2 + F)])
    app.dependency_overrides[get_neo4j_driver] = lambda: Driver()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_explain_ok(client):
    r = client.post("/explain/100", headers=H)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["address"] == "100"
    assert 0 < len(j["shap_top_features"]) <= 10
    edges = j["subgraph_explanation"]["important_edges"]
    assert [e["dst"] for e in edges] == ["101", "107"]
    assert all(e["importance_score"] > 0 for e in edges)
    assert len(j["rationale"]) > 5


def test_explain_unknown_and_nonnumeric(client):
    assert client.post("/explain/555", headers=H).status_code == 404
    assert client.post("/explain/abc", headers=H).status_code == 404


def test_explain_503_without_shap_model(client, monkeypatch):
    monkeypatch.setattr(ex, "_shap_tree_explainer", None)
    r = client.post("/explain/100", headers=H)
    assert r.status_code == 503 and "xgb_baseline" in r.text


def test_explain_uses_khop_subgraph_and_worker_thread():
    import inspect
    from src.explain import gnn_explainer

    assert "k_hop_subgraph" in inspect.getsource(gnn_explainer.explain_node)
    assert "asyncio.to_thread" in inspect.getsource(ex.explain_address)


def test_serving_checkpoints_and_scaler_load():
    import json
    import joblib
    from pathlib import Path
    from src.serving.score_batch import load_model_from_config

    cfg_p = Path("checkpoints/model_config.json")
    ckpt_p = Path("checkpoints/best_model.pt")
    scaler_p = Path("checkpoints/scaler.pkl")
    xgb_p = Path("checkpoints/xgb_baseline.pkl")
    assert cfg_p.exists() and ckpt_p.exists() and scaler_p.exists() and xgb_p.exists()
    model, cfg = load_model_from_config(str(ckpt_p), str(cfg_p))
    scaler = joblib.load(scaler_p)
    xgb = joblib.load(xgb_p)
    assert cfg["in_channels"] == 165
    assert scaler.n_features_in_ == 165
    assert xgb.n_features_in_ == 165
    x = torch.zeros(2, 165)
    with torch.no_grad():
        out = model(x, torch.tensor([[0, 1], [1, 0]], dtype=torch.long))
    assert out.shape == (2, 2)

