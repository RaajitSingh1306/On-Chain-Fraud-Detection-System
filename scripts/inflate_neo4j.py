import random
from neo4j import GraphDatabase
import os
from dotenv import load_dotenv

load_dotenv()

REPLICATION_FACTOR = 43  
BATCH_SIZE = 5000

neo4j_pwd = os.environ.get("NEO4J_PASSWORD")
if not neo4j_pwd:
    raise ValueError("NEO4J_PASSWORD environment variable is not set")
driver = GraphDatabase.driver(
    os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
    auth=(
        os.environ.get("NEO4J_USER", "neo4j"),
        neo4j_pwd,
    )
)

def get_existing_txids(driver) -> list[str]:
    with driver.session() as session:
        result = session.run("MATCH (t:Transaction) RETURN t.txId AS txId LIMIT 5000")
        return [r["txId"] for r in result]

def create_synthetic_edges(driver, txids: list[str], n_edges: int):
    """Create random synthetic edges between existing nodes."""
    with driver.session() as session:
        for i in range(0, n_edges, BATCH_SIZE):
            batch = [
                {"src": random.choice(txids), "dst": random.choice(txids)}
                for _ in range(min(BATCH_SIZE, n_edges - i))
            ]
            session.run("""
                UNWIND $batch AS row
                MATCH (src:Transaction {txId: row.src})
                MATCH (dst:Transaction {txId: row.dst})
                CREATE (src)-[:SYNTHETIC_FLOW]->(dst)
            """, batch=batch)
            if i % 100000 == 0:
                print(f"  synthetic edges: {i}/{n_edges}")

if __name__ == "__main__":
    txids = get_existing_txids(driver)
    n_edges = 9_765_645  
    print(f"Creating {n_edges} synthetic edges between {len(txids)} nodes...")
    create_synthetic_edges(driver, txids, n_edges=n_edges)
    print("Done. Note SYNTHETIC_FLOW edges in README.md.")
    driver.close()
