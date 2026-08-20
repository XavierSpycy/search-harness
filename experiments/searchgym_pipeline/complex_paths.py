"""Complex (parallel / combo) path construction.

Clean-room reimplementation of SearchGym's complex-path stage: pair
disjoint simple paths into parallel questions (same-type numerical,
same-type entity comparison, different types) or chain them into combo
questions via a shared entity.
"""

import random
from collections import defaultdict

from experiments.searchgym_pipeline.schema import ENTITY_TYPES

NUMERICAL_TYPES = {
    "Population Count", "GDP", "Area", "Ethnic Group Count", "City Count",
    "University Count", "Company Count", "Student Count", "Faculty Count",
    "Professor Count", "Research Project Count", "Research Publication Count",
    "Award Count", "Research Patent Count", "University Rank",
    "Employee Count", "Department Count", "Product Count",
    "Franchise Count", "Franchise Revenue", "Year",
}

# per-type candidate attributes for entity-comparison questions
COMMON_NUMERICAL_ATTRS = {
    "Person": ["birth_year"],
    "Country": ["population", "gdp", "total_area", "number_of_ethnic_groups"],
    "City": ["population", "total_area", "gdp", "number_of_universities", "number_of_companies"],
    "University": ["students", "faculties", "professors", "projects", "publications", "awards", "patents", "university_rank"],
    "Company": ["employees", "departments", "products", "franchise_count", "franchise_revenue", "founded_year"],
}


def _path_nodes(path):
    ids = set()
    for edge in path["detailed_path"]:
        ids.add(edge["source_id"])
        ids.add(edge["target_id"])
    return ids


def _path_edges(path):
    return set(path["path_edges"])


def _disjoint(p1, p2):
    return not (_path_nodes(p1) & _path_nodes(p2)) and not (_path_edges(p1) & _path_edges(p2))


def _pair_signature(p1, p2):
    return frozenset([frozenset(_path_edges(p1)), frozenset(_path_edges(p2))])


def _hop_kind(p1, p2):
    single1, single2 = p1["path_length"] == 1, p2["path_length"] == 1
    if single1 and single2:
        return "ss"
    if single1 or single2:
        return "sm"
    return "mm"


def _sub_kind_label(p1, p2):
    a, b = sorted([p1["path_length"], p2["path_length"]])
    if a == 1 and b == 1:
        return "parallel single-hop"
    if a == 1:
        return f"parallel single-hop + {b}-hop"
    return f"parallel {a}-hop + {b}-hop"


def _iter_pairs(paths_by_type, rng, max_attempts, signature_seen):
    """Yield disjoint, unique pairs grouped by answer type."""
    attempts = 0
    for answer_type, paths in paths_by_type.items():
        if len(paths) < 2:
            continue
        rng.shuffle(paths)
        for i, p1 in enumerate(paths):
            for p2 in paths[i + 1 :]:
                attempts += 1
                if attempts > max_attempts:
                    return
                if not _disjoint(p1, p2):
                    continue
                sig = _pair_signature(p1, p2)
                if sig in signature_seen:
                    continue
                signature_seen.add(sig)
                yield answer_type, p1, p2


def _base_record(p1, p2, path_id, path_type, **extra):
    return {
        "path_id": path_id,
        "path_type": path_type,
        "original_path_ids": [p1["path_id"], p2["path_id"]],
        "path_edges": [p1["path_edges"], p2["path_edges"]],
        "path_description": [p1["path_description"], p2["path_description"]],
        "answers": [p1["answer"], p2["answer"]],
        "answer_type": [p1["answer_type"], p2["answer_type"]],
        **extra,
    }


def build_parallel_numerical(paths, quota_per_kind, *, seed=42, max_attempts=20000):
    """Pairs whose answers share a numerical type; ss/sm/mm sub-kinds."""
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for p in paths:
        if p["path_length"] <= 6 and p["answer_type"] in NUMERICAL_TYPES:
            grouped[p["answer_type"]].append(p)
    out = []
    counters = {"ss": 0, "sm": 0, "mm": 0}
    signature_seen = set()
    for answer_type, p1, p2 in _iter_pairs(grouped, rng, max_attempts, signature_seen):
        kind = _hop_kind(p1, p2)
        if counters[kind] >= quota_per_kind[kind]:
            continue
        counters[kind] += 1
        out.append(
            _base_record(
                p1, p2,
                path_id=f"parallel_{kind}_{counters[kind]:04d}",
                path_type=_sub_kind_label(p1, p2),
            )
        )
    return out


def _common_numerical_attr(p1, p2, rng):
    """For entity-comparison pairs: a numerical attribute present on both
    answer nodes whose value type isn't already the pair's answer type."""
    attr1, attr2 = p1["detailed_path"][-1], p2["detailed_path"][-1]
    candidates = COMMON_NUMERICAL_ATTRS.get(attr1["target_type"], [])
    rng.shuffle(candidates)
    for attr_name in candidates:
        if attr_name == attr1["edge_type"] or attr_name == attr2["edge_type"]:
            continue
        # value lookup requires node attributes: consult stored node info
        v1 = _node_attribute(attr1["target_id"], attr_name)
        v2 = _node_attribute(attr2["target_id"], attr_name)
        if v1 is not None and v2 is not None and isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            return attr_name, v1, v2
    return None


_NODE_ATTRS = {}  # populated by pipeline orchestrator


def _register_nodes(nodes_by_type):
    for group in nodes_by_type.values():
        for node in group:
            values = {}
            for attr_name, attr_value in node["attributes"].items():
                if "name" in attr_value:
                    values[attr_name] = attr_value["name"]
            _NODE_ATTRS[node["node_id"]] = values


def _node_attribute(node_id, attr_name):
    return _NODE_ATTRS.get(node_id, {}).get(attr_name)


def build_parallel_entity(paths, quota_per_kind, *, seed=42, max_attempts=20000):
    """Pairs whose answers are entities of the same type, compared on a
    shared numerical attribute."""
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for p in paths:
        if p["path_length"] <= 6 and p["answer_type"] in ENTITY_TYPES:
            grouped[p["answer_type"]].append(p)
    out = []
    counters = {"ss": 0, "sm": 0, "mm": 0}
    signature_seen = set()
    for answer_type, p1, p2 in _iter_pairs(grouped, rng, max_attempts, signature_seen):
        kind = _hop_kind(p1, p2)
        if counters[kind] >= quota_per_kind[kind]:
            continue
        common = _common_numerical_attr(p1, p2, rng)
        if common is None:
            continue
        attr_name, v1, v2 = common
        counters[kind] += 1
        out.append(
            _base_record(
                p1, p2,
                path_id=f"parallel_same_node_{kind}_{counters[kind]:04d}",
                path_type="parallel node " + _sub_kind_label(p1, p2).split(" ", 1)[1],
                answer_entity_type=answer_type,
                answer_nodes=[p1["detailed_path"][-1]["target_id"], p2["detailed_path"][-1]["target_id"]],
                same_numerical_attribute=[attr_name, attr_name],
                same_numerical_attribute_value=[v1, v2],
            )
        )
    return out


def build_parallel_diff_type(paths, quota_per_kind, *, seed=42, max_attempts=20000):
    """Pairs whose answers have different types."""
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for p in paths:
        if p["path_length"] <= 6:
            grouped[p["answer_type"]].append(p)
    out = []
    counters = {"ss": 0, "sm": 0, "mm": 0}
    signature_seen = set()
    types = list(grouped.keys())
    rng.shuffle(types)
    for i, t1 in enumerate(types):
        for t2 in types[i + 1 :]:
            pairs = []
            for p1 in grouped[t1]:
                for p2 in grouped[t2]:
                    if _disjoint(p1, p2):
                        sig = _pair_signature(p1, p2)
                        if sig not in signature_seen:
                            signature_seen.add(sig)
                            pairs.append((p1, p2))
            rng.shuffle(pairs)
            for p1, p2 in pairs:
                kind = _hop_kind(p1, p2)
                if counters[kind] >= quota_per_kind[kind]:
                    continue
                counters[kind] += 1
                out.append(
                    _base_record(
                        p1, p2,
                        path_id=f"parallel_diff_{kind}_{counters[kind]:04d}",
                        path_type="parallel different type " + _sub_kind_label(p1, p2).split(" ", 2)[2] if False else "parallel different type",
                    )
                )
                if all(counters[k] >= quota_per_kind[k] for k in counters):
                    return out
    return out


def build_combo(paths, quota_per_total_hop, *, seed=42, max_attempts=20000):
    """Chain two disjoint paths where p1's answer entity is p2's start."""
    rng = random.Random(seed)
    by_first_name = defaultdict(list)
    for p in paths:
        if p["path_length"] <= 6:
            by_first_name[p["detailed_path"][0]["source_name"]].append(p)

    out = []
    counters = defaultdict(int)
    signature_seen = set()
    for p1 in paths:
        if p1["path_length"] > 6:
            continue
        candidates = by_first_name.get(p1["answer"], [])
        for p2 in candidates:
            if not _disjoint(p1, p2):
                continue
            sig = frozenset([frozenset(_path_edges(p1)), frozenset(_path_edges(p2))])
            if sig in signature_seen:
                continue
            signature_seen.add(sig)
            total = p1["path_length"] + p2["path_length"]
            if total not in quota_per_total_hop or counters[total] >= quota_per_total_hop[total]:
                continue
            counters[total] += 1
            out.append(
                {
                    "path_id": f"combo_combined_{total}_hop_{counters[total]}",
                    "path_type": f"combo {total}-hop",
                    "path_edges": [p1["path_edges"], p2["path_edges"]],
                    "path_description": [p1["path_description"], p2["path_description"]],
                    "answers": [p1["answer"], p2["answer"]],
                    "answer_types": [p1["answer_type"], p2["answer_type"]],
                    "combination_method": "path_combination",
                    "first_path_id": p1["path_id"],
                    "second_path_id": p2["path_id"],
                    "connection_point": p1["answer"],
                }
            )
            if all(counters[k] >= v for k, v in quota_per_total_hop.items()):
                return out
    return out


def build_complex_paths(paths, config: dict, *, seed: int = 42) -> dict:
    """All four complex classes; config: {kind: per-kind quotas}."""
    return {
        "parallel_same_type_numerical": build_parallel_numerical(
            paths, config["parallel"], seed=seed
        ),
        "parallel_same_type_entity": build_parallel_entity(
            paths, config["parallel"], seed=seed
        ),
        "parallel_diff_type": build_parallel_diff_type(
            paths, config["parallel"], seed=seed
        ),
        "combo": build_combo(paths, config["combo"], seed=seed),
    }
