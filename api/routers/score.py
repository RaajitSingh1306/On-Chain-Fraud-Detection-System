"""FastAPI endpoint for batch lookup of pre-computed transaction risk scores."""

from fastapi import APIRouter, Depends

try:
    from neo4j import AsyncDriver
except ImportError:
    AsyncDriver = type("AsyncDriver", (), {})

try:
    from api.deps import get_neo4j_driver
    from api.middleware.auth import verify_api_key
except ImportError:

    async def get_neo4j_driver(): yield None
    async def verify_api_key(): pass

from api.models.requests import BatchScoreRequest
from api.txid import parse_tx_id

router = APIRouter(dependencies=[Depends(verify_api_key)])

@router.post("")
async def batch_score(
    body: BatchScoreRequest,
    driver: AsyncDriver = Depends(get_neo4j_driver),
):
    """
    Look up pre-computed scores for multiple addresses.
    Scores come from Neo4j (written by nightly batch job) — no GNN inference.
    Max 1000 addresses per request.
    """
    addresses = body.addresses[:1000]  

    records = []
    if driver is not None:
        async with driver.session() as session:
            result = await session.run(
                """
                UNWIND $addresses AS addr
                MATCH (t:Transaction {txId: addr})
                RETURN t.txId AS address,
                       t.risk_score AS risk_score,
                       t.predicted_label AS predicted_label,
                       t.confidence AS confidence
                """,
                addresses=[parse_tx_id(a) for a in addresses if parse_tx_id(a) is not None]
            )
            records = []
            async for record in result:
                row_dict = record.data()
                row_dict["address"] = str(row_dict["address"])
                records.append(row_dict)

    found = {record.get("address") for record in records}
    for addr in addresses:
        if addr not in found:
            records.append({
                "address": addr,
                "risk_score": None,
                "predicted_label": "not_found",
                "confidence": None,
            })

    return records
