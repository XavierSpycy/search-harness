"""Edge (KG relation) construction.

Clean-room reimplementation of SearchGym's edge stage: forward edges
from entity attributes, synthetic attr-value nodes for literals, reverse
edges with empirical mapping types, and need_access flags derived from
the abstract-visible attribute snapshot.
"""

from experiments.searchgym_pipeline.schema import SCHEMA, VALUE_TYPE_LABELS

REVERSE_RELATION = {
    "located_country": "located_country_of",
    "capital_of": "capital_city",
    "located_city": "located_city_of",
    "headquarter_city": "headquarter_city_of",
    "birth_city": "birth_city_of",
    "current_living_city": "current_living_city_of",
    "university_attended": "university_attended_by",
    "current_working_company": "current_working_company_of",
    "father": "father_of",
    "mother": "mother_of",
    "spouse": "spouse_of",
    "leader_of_country": "leader_of_country_for",
    "mayor_of_city": "mayor_of_city_for",
    "best_friend": "best_friend_of",
    "sister_country": "sister_country_of",
    "sister_city": "sister_city_of",
}

# reverse relation -> original relation (for need_access on entity targets)
REVERSE_TO_ORIGINAL = {v: k for k, v in REVERSE_RELATION.items()}


def _reverse_relation(edge_type: str) -> str:
    if edge_type in REVERSE_RELATION:
        return REVERSE_RELATION[edge_type]
    if edge_type.endswith("_of"):
        return edge_type[:-3]
    return edge_type + "_of"


def _mapping_type(node_type: str, attr_name: str) -> str:
    spec = SCHEMA[node_type].get(attr_name)
    if spec is not None:
        return spec[2]
    return "1-1"


def _target_for_value(attr_name, value, target_type):
    """Synthetic node for a literal attribute value."""
    return {
        "id": f"attr_{attr_name}_{value}",
        "name": value,
        "type": target_type,
    }


def build_edges(nodes_by_type: dict) -> dict:
    forward = []
    counter = 0
    nodes = [n for group in nodes_by_type.values() for n in group]
    id2node = {n["node_id"]: n for n in nodes}

    for node in nodes:
        for attr_name, attr_value in node["attributes"].items():
            spec = SCHEMA[node["node_type"]].get(attr_name)
            mapping = spec[2] if spec is not None else "1-1"
            if "node_id" in attr_value:  # entity attribute
                target_id = attr_value["node_id"]
                target_type = attr_value["type"]
                target_name = attr_value["name"]
                edge = {
                    "edge_id": f"e_{counter}",
                    "edge_type": attr_name,
                    "source_id": node["node_id"],
                    "source_type": node["node_type"],
                    "source_name": node["name"],
                    "target_id": target_id,
                    "target_type": target_type,
                    "target_name": target_name,
                    "mapping_type": mapping,
                    "need_access": None,
                }
            else:  # literal attribute -> synthetic value node
                value = attr_value["name"]
                target_type = attr_value["type"]
                edge = {
                    "edge_id": f"e_{counter}",
                    "edge_type": attr_name,
                    "source_id": node["node_id"],
                    "source_type": node["node_type"],
                    "source_name": node["name"],
                    "target_id": f"attr_{attr_name}_{value}",
                    "target_type": target_type,
                    "target_name": value,
                    "mapping_type": mapping,
                    "need_access": None,
                }
            edge["need_access"] = _forward_need_access(node, attr_name, attr_value)
            forward.append(edge)
            counter += 1

    reverse = []
    for edge in forward:
        counter += 1
        rev = {
            "edge_id": f"e_{counter}",
            "edge_type": _reverse_relation(edge["edge_type"]),
            "source_id": edge["target_id"],
            "source_type": edge["target_type"],
            "source_name": edge["target_name"],
            "target_id": edge["source_id"],
            "target_type": edge["source_type"],
            "target_name": edge["source_name"],
            "mapping_type": None,
            "need_access": _reverse_need_access(edge, id2node),
        }
        reverse.append(rev)

    # empirical reverse mapping type: count actual sources per (target, type)
    source_counts = {}
    for rev in reverse:
        key = (rev["target_id"], rev["edge_type"])
        source_counts[key] = source_counts.get(key, 0) + 1
    for rev in reverse:
        rev["mapping_type"] = "1-1" if source_counts[(rev["target_id"], rev["edge_type"])] == 1 else "1-n"

    return {"forward": forward, "reverse": reverse, "all": forward + reverse}


def _forward_need_access(node, attr_name, attr_value) -> bool:
    """True when the relation is NOT answerable from the source's abstract."""
    if "node_id" in attr_value:
        # entity target: resolvable only if the attribute is in the abstract
        return attr_name not in node.get("attributes_in_abstracts", set())
    # literal value: values are never described by name in abstracts
    return True


def _reverse_need_access(forward_edge, id2node) -> bool:
    """Reverse of an edge: answerable only if the target entity's abstract
    contains the original attribute (e.g. located_country_of -> located_country)."""
    target_id = forward_edge["source_id"]
    node = id2node.get(target_id)
    if node is None:
        return True
    original_attr = REVERSE_TO_ORIGINAL.get(_reverse_relation(forward_edge["edge_type"]), None)
    if original_attr is None:
        original_attr = forward_edge["edge_type"]
    return original_attr not in node.get("attributes_in_abstracts", set())
