"""Elliptic txIds are stored in Neo4j as integers (src/etl/load_neo4j.py).

Neo4j does not coerce types: a string parameter never matches an integer
property. The API accepts ids as strings (URL / JSON) and converts here.
"""
from fastapi import HTTPException


def parse_tx_id(address: str):
    """Return the int txId, or None if address is not a plain ASCII integer."""
    if address.isascii() and address.isdigit():
        return int(address)
    return None


def require_tx_id(address: str) -> int:
    tx_id = parse_tx_id(address)
    if tx_id is None:
        raise HTTPException(status_code=404, detail=f"Address not found: {address}")
    return tx_id
