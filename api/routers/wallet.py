from fastapi import APIRouter, Depends, HTTPException, Path, Query
from typing import Annotated
from neo4j import AsyncDriver
from redis.asyncio import Redis
import json
import hashlib

from api.deps import get_neo4j_driver, get_redis
from api.middleware.auth import verify_api_key
from api.txid import require_tx_id
from api.models.responses import WalletResponse, SubgraphResponse, PathResponse

router = APIRouter(dependencies=[Depends(verify_api_key)])

AddressParam = Annotated[
    str,
    Path(pattern=r'^[a-zA-Z0-9_\-]{1,100}$', description="Transaction address")
]

QueryAddress = Annotated[
    str,
    Query(pattern=r'^[a-zA-Z0-9_\-]{1,100}$', description="Transaction id")
]

@router.get("/{address}", response_model=WalletResponse)
async def get_wallet(
    address: AddressParam,
    driver: AsyncDriver = Depends(get_neo4j_driver),
    redis: Redis = Depends(get_redis),
):

    tx_id = require_tx_id(address)
    cache_key = f"v2:score:{hashlib.sha256(address.encode()).hexdigest()[:16]}:{address}"
    cached = await redis.get(cache_key)
    if cached:
        return json.loads(cached)

    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (t:Transaction {txId: $address})
            RETURN t.txId AS address, t.risk_score AS risk_score,
                   t.predicted_label AS predicted_label, t.confidence AS confidence,
                   t.timeStep AS timeStep, t.communityId AS communityId
            """,
            address=tx_id
        )
        record = await result.single()

    if not record:
        raise HTTPException(status_code=404, detail=f"Address not found: {address}")

    payload = dict(record)
    payload["address"] = str(payload["address"])

    if payload.get("risk_score") is None:
        payload["risk_score"] = 0.0
    if payload.get("predicted_label") is None:
        payload["predicted_label"] = "unknown"
    if payload.get("confidence") is None:
        payload["confidence"] = 0.0

    await redis.set(cache_key, json.dumps(payload), ex=3600)
    return payload

@router.get("/{address}/subgraph", response_model=SubgraphResponse)
async def get_subgraph(
    address: AddressParam,
    hops: int = 2,
    driver: AsyncDriver = Depends(get_neo4j_driver),
):
    tx_id = require_tx_id(address)
    safe_hops = max(1, min(hops, 2))  

    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (start:Transaction {txId: $address})
            CALL apoc.path.subgraphAll(start, {
                maxLevel: $max_level, 
                limit: 200,
                labelFilter: '+Transaction'
            })
            YIELD nodes, relationships
            RETURN nodes, relationships
            """,
            address=tx_id,
            max_level=safe_hops,
        )
        record = await result.single()

    if not record:
        raise HTTPException(status_code=404, detail=f"Address not found: {address}")

    nodes = [
        {
            "id": str(n["txId"]),
            "risk_score": n.get("risk_score", 0.0) or 0.0,
            "predicted_label": n.get("predicted_label", "unknown") or "unknown",
            "communityId": -1 if n.get("communityId") is None else n.get("communityId"),
            "timeStep": n.get("timeStep", 0) or 0,
        }
        for n in record["nodes"][:200]  
    ]
    edges = [
        {"src": str(r.start_node["txId"]), "dst": str(r.end_node["txId"])}
        for r in record["relationships"]
    ]

    return {
        "address": address,
        "nodes": nodes,
        "edges": edges,
        "hops": safe_hops,
        "node_count": len(nodes),
    }

@router.get("/path/find", response_model=PathResponse)
async def get_path(
    src: QueryAddress,
    dst: QueryAddress,
    max_hops: int = 10,
    driver: AsyncDriver = Depends(get_neo4j_driver),
):
    """Shortest path between two addresses (Cypher shortestPath)."""
    safe_max = max(1, min(max_hops, 10))
    src_id = require_tx_id(src)
    dst_id = require_tx_id(dst)

    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (src:Transaction {txId: $src}), (dst:Transaction {txId: $dst})
            MATCH path = shortestPath((src)-[:FLOWS_TO*1..__MAX_HOPS__]->(dst))
            RETURN [n IN nodes(path) | {
                id: n.txId,
                risk_score: n.risk_score,
                predicted_label: n.predicted_label,
                timeStep: n.timeStep
            }] AS path_nodes,
            length(path) AS hops
            """.replace("__MAX_HOPS__", str(safe_max)),
            src=src_id, dst=dst_id
        )
        record = await result.single()

    if not record:
        return {"src": src, "dst": dst, "found": False, "path_nodes": [], "hops": None}

    return {
        "src": src,
        "dst": dst,
        "found": True,
        "path_nodes": [{**n, "id": str(n["id"])} for n in record["path_nodes"]],
        "hops": record["hops"],
    }
