"""Weights & Biases hyperparameter sweep runner for GraphSAGE and GAT."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import wandb
from src.models.graphsage import GraphSAGE
from src.models.gat import GAT
from src.models.train import train
from src.features.build_pyg import load_pyg_data

def sweep_train():
    """Run a single W&B sweep trial using hyperparameters from wandb.config."""
    wandb.init()
    config = wandb.config

    data = load_pyg_data("data/processed/features_combined.parquet")

    if config.model_type == "graphsage":
        model = GraphSAGE(
            in_channels=data.x.shape[1],
            hidden_channels=config.hidden_channels,
            out_channels=2,
            num_layers=config.num_layers,
            dropout=config.dropout,
            aggr=config.aggr,
        )
    else:
        model = GAT(
            in_channels=data.x.shape[1],
            hidden_channels=config.hidden_channels,
            out_channels=2,
            dropout=config.dropout,

        )

    os.makedirs("checkpoints", exist_ok=True)
    train(
        model=model,
        data=data,
        config=dict(config),
        checkpoint_path=f"checkpoints/sweep_{wandb.run.id}.pt",
        use_wandb=True,
    )

if __name__ == "__main__":

    sweep_id = wandb.sweep(
        sweep=open("src/models/sweep_config.yaml"),
        project="onchain-fraud-gnn"
    )
    wandb.agent(sweep_id, function=sweep_train, count=30)
