"""GNNExplainer helpers for producing 3-hop subgraph explanations per node."""

import torch
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.data import Data

def build_gnn_explainer(model: torch.nn.Module) -> Explainer:
    """
    Build GNNExplainer instance.

    Expected runtime: 1-5 seconds per node.
    Do NOT precompute or cache — explanations are instance-specific.
    """
    return Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=200),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="node",
            return_type="raw",
        ),
    )

def explain_node(
    explainer: Explainer,
    data: Data,
    node_idx: int,
) -> dict:
    """
    Explain a single node.

    Args:
        explainer: Built GNNExplainer instance
        data: Full PyG Data object
        node_idx: Integer index of the target node

    Returns:
        dict with node_mask, edge_mask, and top-k indices
    """
    from torch_geometric.utils import k_hop_subgraph

    # Explain only the 3-hop computation subgraph (matches a 3-layer GraphSAGE receptive field)
    subset, sub_edge_index, mapping, _ = k_hop_subgraph(
        node_idx, 3, data.edge_index, relabel_nodes=True, num_nodes=data.x.size(0)
    )
    center = int(mapping.view(-1)[0])
    explanation = explainer(
        x=data.x[subset],
        edge_index=sub_edge_index,
        index=center,
    )

    node_mask = explanation.node_mask
    edge_mask = explanation.edge_mask

    feature_importance = node_mask[center].abs()
    top_k_features = torch.topk(feature_importance, k=min(10, len(feature_importance)))

    top_k_edges = torch.topk(edge_mask, k=min(10, len(edge_mask)))

    return {
        "subset": subset.detach().cpu(),
        "sub_edge_index": sub_edge_index.detach().cpu(),
        "center": center,
        "node_mask": node_mask.detach().cpu(),
        "edge_mask": edge_mask.detach().cpu(),
        "top_feature_indices": top_k_features.indices.tolist(),
        "top_feature_values": top_k_features.values.tolist(),
        "top_edge_indices": top_k_edges.indices.tolist(),
        "top_edge_values": top_k_edges.values.tolist(),
    }
