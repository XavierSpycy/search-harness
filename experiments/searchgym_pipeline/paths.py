"""Simple reasoning-path sampling over the synthetic KG.

Clean-room reimplementation of SearchGym's path stage: DFS over forward
edges, two classes (needs-access / no-access), uniqueness via edge-id
signatures, per-hop quotas.
"""

import random
from collections import defaultdict


def _usable_edges(edges, require_access):
    """Edges traversable for simple paths: mapping 1-1/n-1, access flag per class."""
    usable = [e for e in edges if e["mapping_type"] in ("1-1", "n-1")]
    if require_access:
        return [e for e in usable if e["need_access"]]
    return [e for e in usable if not e["need_access"]]


def _dfs_paths(start_nodes, adjacency, require_access, max_hops, signature_seen, per_hop_quotas, rng):
    """DFS sampling of acyclic paths; returns dict hop -> list of paths."""
    found = defaultdict(list)

    def dfs(node_id, path, visited_nodes, visited_edges, access_count):
        hop = len(path)
        if hop > 0 and access_count >= (1 if require_access else 0) and (not require_access or access_count >= 1):
            if hop <= max_hops and len(found[hop]) < per_hop_quotas.get(hop, 0):
                signature = tuple(sorted(e["edge_id"] for e in path))
                if signature not in signature_seen:
                    signature_seen.add(signature)
                    found[hop].append(list(path))
        if hop >= max_hops:
            return
        for edge in adjacency.get(node_id, []):
            if edge["edge_id"] in visited_edges or edge["target_id"] in visited_nodes:
                continue
            if require_access and access_count == 0 and not edge["need_access"]:
                # for the access class, wait until we cross an access edge before
                # adding no-access edges (mirrors the original's pruning)
                continue
            dfs(
                edge["target_id"],
                path + [edge],
                visited_nodes | {edge["target_id"]},
                visited_edges | {edge["edge_id"]},
                access_count + (1 if edge["need_access"] else 0),
            )

    start_list = list(start_nodes)
    rng.shuffle(start_list)
    for node_id in start_list:
        dfs(node_id, [], {node_id}, set(), 0)
        if all(len(v) >= per_hop_quotas.get(k, 0) for k, v in found.items()):
            # quota check is loose: keep going a bit, break early if saturated
            saturated = all(
                len(found[k]) >= per_hop_quotas.get(k, 0) for k in per_hop_quotas
            )
            if saturated:
                break
    return found


def _format_path(path, counter_by_hop):
    hop = len(path)
    counter_by_hop[hop] = counter_by_hop.get(hop, 0) + 1
    path_id = f"forward_{hop}_hop_{counter_by_hop[hop]}"
    description_parts = []
    for i, edge in enumerate(path):
        rel = edge["edge_type"] + ("(need_access)" if edge["need_access"] else "")
        if i == 0:
            description_parts.append(f"{edge['source_name']} -> {rel} -> {edge['target_name']}")
        else:
            description_parts.append(f"{rel} -> {edge['target_name']}")
    last_edge = path[-1]
    return {
        "path_id": path_id,
        "path_type": f"{hop}-hop",
        "path_edges": [e["edge_id"] for e in path],
        "path_description": " -> ".join(description_parts),
        "answer": str(last_edge["target_name"]),
        "answer_type": last_edge["target_type"],
        "path_length": hop,
        "access_count": sum(1 for e in path if e["need_access"]),
        "need_access": any(e["need_access"] for e in path),
        "detailed_path": [
            {
                "edge_id": e["edge_id"],
                "source_id": e["source_id"],
                "source_name": e["source_name"],
                "source_type": e["source_type"],
                "target_id": e["target_id"],
                "target_name": e["target_name"],
                "target_type": e["target_type"],
                "edge_type": e["edge_type"],
                "mapping_type": e["mapping_type"],
                "need_access": e["need_access"],
            }
            for e in path
        ],
    }


def build_paths(edges, per_hop_quotas: dict, *, seed: int = 42) -> list:
    """Sample simple forward paths for both access classes.

    per_hop_quotas: {hop: target_count} for the need_access class; the
    no-access class uses the same quotas (callers may pass their own).
    """
    rng = random.Random(seed)
    adjacency = defaultdict(list)
    start_ids = set()
    for edge in edges:
        adjacency[edge["source_id"]].append(edge)
        start_ids.add(edge["source_id"])

    all_paths = []
    for require_access in (True, False):
        usable = _usable_edges(edges, require_access)
        adj = defaultdict(list)
        starts = set()
        for edge in usable:
            adj[edge["source_id"]].append(edge)
            starts.add(edge["source_id"])
        signature_seen = set()
        found = _dfs_paths(starts, adj, require_access, max(per_hop_quotas), signature_seen, per_hop_quotas, rng)
        for hop in sorted(found):
            for path in found[hop]:
                all_paths.append((require_access, path))

    counter_by_hop = {}
    formatted = []
    # shuffle class-interleaved paths for output variety
    rng.shuffle(all_paths)
    for _require_access, path in all_paths:
        formatted.append(_format_path(path, counter_by_hop))
    return formatted
