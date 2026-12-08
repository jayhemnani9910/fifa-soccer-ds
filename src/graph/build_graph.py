"""Construct windowed interaction graphs from tracked detections."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from itertools import combinations

import torch
from torch_geometric.data import Data

from src.track.bytetrack_runtime import Tracklets

logger = logging.getLogger(__name__)


def _bbox_to_tensor(bbox: Sequence[float]) -> torch.Tensor:
    coords = list(bbox)
    if len(coords) != 4:
        coords = coords[:4] + [0.0] * max(0, 4 - len(coords))
    return torch.tensor(coords, dtype=torch.float32)


def _center(bbox_tensor: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = bbox_tensor
    return torch.stack(((x1 + x2) / 2.0, (y1 + y2) / 2.0))


def build_track_graph(
    track_windows: list[Tracklets],
    window: int = 30,
    distance_threshold: float = 80.0,
    include_temporal_edges: bool = True,
    max_spatial_edges: int = 1000,  # Memory safety limit
):
    """Create a graph of tracked entities using spatial proximity with memory optimization."""

    if not track_windows:
        raise ValueError("track_windows must contain at least one frame.")

    active = track_windows[-window:]
    nodes: list[torch.Tensor] = []
    node_meta: list[tuple[int, int]] = []
    node_lookup: dict[tuple[int, int], int] = {}
    frame_to_nodes: dict[int, list[int]] = {}

    # Build nodes with memory tracking
    for frame in active:
        remaining_capacity = 1000 - len(nodes)
        if remaining_capacity <= 0:
            logger.warning("Reached graph node limit (1000); truncating remaining frames")
            break

        frame_tracks = frame.items[:remaining_capacity]
        if len(frame_tracks) < len(frame.items):
            logger.warning("Reached graph node limit (1000); truncating frame %d", frame.frame_id)

        for track in frame_tracks:
            node_idx = len(nodes)
            tensor = _bbox_to_tensor(track.bbox)
            nodes.append(tensor)
            node_meta.append((frame.frame_id, track.track_id))
            node_lookup[(frame.frame_id, track.track_id)] = node_idx
            frame_to_nodes.setdefault(frame.frame_id, []).append(node_idx)

    edges: list[tuple[int, int]] = []

    # Build temporal edges (memory efficient)
    if include_temporal_edges:
        temporal_lookup: dict[int, tuple[int, int]] = {}
        for frame in active:
            for track in frame.items:
                key = track.track_id
                current_idx = node_lookup.get((frame.frame_id, track.track_id))
                if current_idx is None:
                    continue
                if key in temporal_lookup:
                    prev_frame, prev_idx = temporal_lookup[key]
                    if frame.frame_id - prev_frame <= window:
                        edges.append((prev_idx, current_idx))
                        edges.append((current_idx, prev_idx))
                temporal_lookup[key] = (frame.frame_id, current_idx)

    # Build spatial edges with memory optimization
    if distance_threshold > 0:
        threshold_sq = distance_threshold**2
        spatial_edges_added = 0

        for _frame_id, node_indices in frame_to_nodes.items():
            if len(node_indices) > 50:  # Skip dense frames
                logger.warning(
                    f"Skipping spatial edges for dense frame with {len(node_indices)} nodes"
                )
                continue

            for idx_a, idx_b in combinations(node_indices, 2):
                if spatial_edges_added >= max_spatial_edges:
                    logger.warning(f"Reached max spatial edges limit ({max_spatial_edges})")
                    break

                center_a = _center(nodes[idx_a])
                center_b = _center(nodes[idx_b])
                distance_sq = torch.sum((center_a - center_b) ** 2).item()
                if distance_sq <= threshold_sq:
                    edges.append((idx_a, idx_b))
                    edges.append((idx_b, idx_a))
                    spatial_edges_added += 2

            if spatial_edges_added >= max_spatial_edges:
                break

    # Create edge index tensor
    edge_index = (
        torch.tensor(edges, dtype=torch.long).t().contiguous()
        if edges
        else torch.empty((2, 0), dtype=torch.long)
    )
    x = torch.stack(nodes) if nodes else torch.empty((0, 4), dtype=torch.float32)

    # Memory usage logging
    memory_mb = (x.numel() * x.element_size() + edge_index.numel() * edge_index.element_size()) / (
        1024 * 1024
    )
    logger.info(f"Graph built: {len(nodes)} nodes, {len(edges)} edges, {memory_mb:.2f}MB")

    return Data(x=x, edge_index=edge_index, meta=node_meta)


def estimate_graph_memory(num_nodes: int, avg_degree: float = 5.0) -> dict[str, int | float]:
    """
    Estimate memory usage for graph construction.

    Args:
        num_nodes: Number of nodes in graph
        avg_degree: Average node degree (typical: 3-8 for soccer)

    Returns:
        Dictionary with memory estimates in MB
    """
    if num_nodes < 0:
        raise ValueError("num_nodes must be non-negative")
    if avg_degree < 0:
        raise ValueError("avg_degree must be non-negative")

    # Sparse COO edge indices, capped at the degree of a complete graph.
    effective_degree = min(avg_degree, max(0, num_nodes - 1))
    num_edges = int(num_nodes * effective_degree)
    node_memory = num_nodes * 4 * 4  # 4 features * 4 bytes
    edge_memory = num_edges * 2 * 8  # torch.long COO indices
    total_memory_mb = (node_memory + edge_memory) / (1024 * 1024)

    # Dense representation for comparison
    dense_edges = num_nodes * (num_nodes - 1) // 2
    dense_memory_mb = (node_memory + dense_edges * 2 * 8) / (1024 * 1024)

    memory_ratio = dense_memory_mb / total_memory_mb if total_memory_mb else 1.0

    return {
        "nodes": num_nodes,
        "sparse_edges": num_edges,
        "dense_edges": dense_edges,
        "sparse_memory_mb": total_memory_mb,
        "dense_memory_mb": dense_memory_mb,
        "memory_ratio": memory_ratio,
    }
