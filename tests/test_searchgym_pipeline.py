"""Unit tests for the programmatic (LLM-free) pipeline stages."""

from experiments.searchgym_pipeline import complex_paths, edges, names, nodes
from experiments.searchgym_pipeline.schema import POST_ABSTRACT_RELATIONS

TINY = {"country": 4, "city": 6, "university": 3, "company": 3, "person": 12}


def _build_world():
    names_by_type = names.generate_all_names(TINY, seed=42, client=None)
    nodes_by_type = nodes.build_all_nodes(TINY, names_by_type, seed=42)
    complex_paths._register_nodes(nodes_by_type)
    return names_by_type, nodes_by_type


def test_name_generation_fallback():
    names_by_type = names.generate_all_names(TINY, seed=42, client=None)
    for entity_type, count in TINY.items():
        assert len(names_by_type[entity_type]) == count
    all_names = [n for ns in names_by_type.values() for n in ns]
    assert len(all_names) == len(set(all_names)), "names must be unique across types"


def test_node_construction():
    _, nodes_by_type = _build_world()
    assert len(nodes_by_type["countries"]) == 4
    assert len(nodes_by_type["cities"]) == 6
    # capitals: first len(countries) cities have capital_of + located_country
    for i, city in enumerate(nodes_by_type["cities"]):
        if i < 4:
            assert "capital_of" in city["attributes"]
        assert "located_country" in city["attributes"]
    # every person has compulsory attrs
    for person in nodes_by_type["persons"]:
        assert "birth_year" in person["attributes"]
        assert "gender" in person["attributes"]
        assert "birth_city" in person["attributes"]
    # relationship attrs are attached after the abstract snapshot
    for group in nodes_by_type.values():
        for node in group:
            for attr in POST_ABSTRACT_RELATIONS:
                if attr in node["attributes"]:
                    assert attr not in node["attributes_in_abstracts"]


def test_edge_construction():
    _, nodes_by_type = _build_world()
    edge_data = edges.build_edges(nodes_by_type)
    forward, reverse = edge_data["forward"], edge_data["reverse"]
    assert len(forward) > 0 and len(reverse) == len(forward)
    for edge in forward + reverse:
        assert edge["mapping_type"] in ("1-1", "n-1", "1-n")
        assert isinstance(edge["need_access"], bool)
        assert edge["target_id"] != edge["source_id"]
    # reverse mapping types are empirical: 1-1 iff single source
    from collections import Counter

    counts = Counter((e["target_id"], e["edge_type"]) for e in reverse)
    for rev in reverse:
        expected = "1-1" if counts[(rev["target_id"], rev["edge_type"])] == 1 else "1-n"
        assert rev["mapping_type"] == expected
    # entity-attribute edges need access iff attr not in abstract;
    # literal-attribute edges always need access (values are unnamed in abstracts)
    id2node = {n["node_id"]: n for g in nodes_by_type.values() for n in g}
    for edge in forward:
        src = id2node.get(edge["source_id"])
        if src is not None and edge["target_id"] in id2node:
            assert edge["need_access"] == (edge["edge_type"] not in src["attributes_in_abstracts"])
        elif src is not None:
            assert edge["need_access"] is True


def test_simple_paths():
    _, nodes_by_type = _build_world()
    edge_data = edges.build_edges(nodes_by_type)
    usable = [e for e in edge_data["forward"] if e["mapping_type"] in ("1-1", "n-1")]
    simple_paths = paths_build(usable, {1: 5, 2: 3}, seed=42)
    assert len(simple_paths) > 0
    for path in simple_paths:
        assert path["path_length"] == len(path["path_edges"]) == len(path["detailed_path"])
        assert path["path_length"] >= 1
        # acyclic: node count == edge count + 1
        node_ids = []
        for e in path["detailed_path"]:
            node_ids.append(e["source_id"])
        node_ids.append(path["detailed_path"][-1]["target_id"])
        assert len(set(node_ids)) == len(node_ids)
        assert path["answer"] == str(path["detailed_path"][-1]["target_name"])


def test_complex_paths_disjointness():
    _, nodes_by_type = _build_world()
    edge_data = edges.build_edges(nodes_by_type)
    usable = [e for e in edge_data["forward"] if e["mapping_type"] in ("1-1", "n-1")]
    simple_paths = paths_build(usable, {1: 8, 2: 6, 3: 4}, seed=42)
    results = complex_paths.build_complex_paths(
        simple_paths,
        {"parallel": {"ss": 3, "sm": 3, "mm": 2}, "combo": {4: 2, 5: 2}},
        seed=42,
    )
    for cls, records in results.items():
        for record in records:
            p1_edges, p2_edges = record["path_edges"]
            assert not set(p1_edges) & set(p2_edges), f"{cls}: paths share edges"
            assert record["answers"][0] != record["answers"][1] or cls == "combo"


def paths_build(edges, quotas, seed=42):
    from experiments.searchgym_pipeline import paths

    return paths.build_paths(edges, quotas, seed=seed)
