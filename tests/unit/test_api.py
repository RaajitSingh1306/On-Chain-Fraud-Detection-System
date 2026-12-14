"""API tests with a fake async Neo4j driver and fake Redis.

The fake driver is strict about types like real Neo4j: txId is stored as an
int (as src/etl/load_neo4j.py writes it), so a str parameter does not match.
It also rejects a parameter inside a variable-length bound.
"""
import os
import sys

os.environ.setdefault("API_KEY", "k")
os.environ.setdefault("NEO4J_PASSWORD", "x")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.deps import get_neo4j_driver, get_redis

NODES = {
    1: dict(txId=1, risk_score=0.9, predicted_label="illicit", confidence=0.9, timeStep=5, communityId=7),
    2: dict(txId=2, risk_score=0.1, predicted_label="licit", confidence=0.9, timeStep=5, communityId=7),
    3: dict(txId=3, risk_score=None, predicted_label=None, confidence=None, timeStep=5, communityId=None),
}
EDGES = [(1, 2), (2, 3)]


class Rec(dict):
    def data(self):
        return dict(self)


class Node(dict):
    pass


class Rel:
    def __init__(self, a, b):
        self.start_node, self.end_node = Node(NODES[a]), Node(NODES[b])


class Result:
    def __init__(self, recs):
        self.recs = recs

    async def single(self):
        return self.recs[0] if self.recs else None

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
        if "UNWIND $addresses" in q:
            return Result([Rec(address=a, **{k: NODES[a][k] for k in ("risk_score", "predicted_label", "confidence")})
                           for a in p["addresses"] if a in NODES])
        if "shortestPath" in q:
            if "$safe_max" in q or "$max_hops" in q:
                raise RuntimeError("Syntax error: parameter in variable-length bound")
            s, d = p["src"], p["dst"]
            if s in NODES and d in NODES and (s, d) in [(1, 3)]:
                ids = [1, 2, 3]
                return Result([Rec(path_nodes=[dict(id=i, risk_score=NODES[i]["risk_score"],
                                                    predicted_label=NODES[i]["predicted_label"],
                                                    timeStep=NODES[i]["timeStep"]) for i in ids], hops=2)])
            return Result([])
        if "subgraphAll" in q:
            a = p["address"]
            if a not in NODES:
                return Result([])
            return Result([Rec(nodes=[Node(n) for n in NODES.values()], relationships=[Rel(*e) for e in EDGES])])
        if "{txId: $address})-[:FLOWS_TO]-" in q:
            a = p["address"]
            return Result([Rec(neighbor_id=y, label=NODES[y]["predicted_label"])
                           for x, y in EDGES if x == a] if a in NODES else [])
        if "{txId: $address}" in q:
            a = p["address"]
            if a not in NODES:
                return Result([])
            n = NODES[a]
            return Result([Rec(address=n["txId"], risk_score=n["risk_score"], predicted_label=n["predicted_label"],
                               confidence=n["confidence"], timeStep=n["timeStep"], communityId=n["communityId"])])
        if "communityId: $cid})" in q and "RETURN t.txId" in q:
            return Result([Rec(txId=n["txId"], risk_score=n["risk_score"], predicted_label=n["predicted_label"],
                               timeStep=n["timeStep"]) for n in NODES.values() if n["communityId"] == p["cid"]])
        if "communityId: $cid})" in q:
            n = 2 if p["cid"] == 7 else 0
            return Result([Rec(size=n, avg_risk=0.5 if n else None, max_risk=0.9 if n else None)])
        if "WHERE t.communityId IS NOT NULL" in q:
            return Result([Rec(communityId=7, size=2, avg_risk=0.5, max_risk=0.9)])
        if "count(n)" in q:
            return Result([Rec(cnt=3)])
        raise AssertionError("unhandled query: " + q)


class Driver:
    def session(self):
        return Session()


class FakeRedis:
    def __init__(self):
        self.d = {}

    async def get(self, k):
        return self.d.get(k)

    async def set(self, k, v, ex=None):
        self.d[k] = v

    async def ping(self):
        return True


H = {"X-API-Key": "k"}


@pytest.fixture()
def client():
    r = FakeRedis()
    app.dependency_overrides[get_neo4j_driver] = lambda: Driver()
    app.dependency_overrides[get_redis] = lambda: r
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_auth_required(client):
    assert client.get("/wallet/1").status_code == 401
    assert client.get("/health").status_code == 200


def test_wallet_found_and_cached(client):
    for _ in range(2):  # second call is served from the cache
        r = client.get("/wallet/1", headers=H)
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["address"] == "1" and j["risk_score"] == 0.9 and j["timeStep"] == 5


def test_wallet_null_scores_default(client):
    r = client.get("/wallet/3", headers=H)
    assert r.status_code == 200, r.text
    assert r.json()["predicted_label"] == "unknown"


def test_wallet_missing_and_nonnumeric(client):
    assert client.get("/wallet/999", headers=H).status_code == 404
    assert client.get("/wallet/abc", headers=H).status_code == 404


def test_subgraph(client):
    r = client.get("/wallet/1/subgraph", headers=H)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["node_count"] == 3 and {"src": "1", "dst": "2"} in j["edges"]
    assert client.get("/wallet/999/subgraph", headers=H).status_code == 404


def test_path(client):
    r = client.get("/wallet/path/find", params={"src": "1", "dst": "3"}, headers=H)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["found"] and j["hops"] == 2 and [n["id"] for n in j["path_nodes"]] == ["1", "2", "3"]
    r = client.get("/wallet/path/find", params={"src": "3", "dst": "1"}, headers=H)
    assert r.status_code == 200 and r.json()["found"] is False


def test_score_batch(client):
    r = client.post("/score", json={"addresses": ["1", "2", "999"]}, headers=H)
    assert r.status_code == 200, r.text
    by = {x["address"]: x for x in r.json()}
    assert by["1"]["risk_score"] == 0.9
    assert by["999"]["predicted_label"] == "not_found"


def test_cluster(client):
    r = client.get("/cluster/list", headers=H)
    assert r.status_code == 200 and r.json()[0]["communityId"] == 7
    assert client.get("/cluster/list", params={"sort": "size"}, headers=H).status_code == 200
    assert client.get("/cluster/list", params={"sort": "max_risk"}, headers=H).status_code == 200
    r = client.get("/cluster/7", headers=H)
    assert r.status_code == 200, r.text
    assert r.json()["size"] == 2 and r.json()["wallets"][0]["txId"] == "1"
    assert client.get("/cluster/99", headers=H).status_code == 404


def test_cluster_sort_parameter_honored():
    import inspect
    from api.routers import cluster

    src = inspect.getsource(cluster.list_clusters)
    assert "ORDER BY avg_risk DESC" not in src or '{"avg_risk":' in src
    assert '["avg_risk", "max_risk", "size"]' in src or '"max_risk": "max_risk"' in src


def test_health_detailed(client):
    r = client.get("/health/detailed", headers=H)
    assert r.status_code == 200 and r.json()["status"] == "healthy"
