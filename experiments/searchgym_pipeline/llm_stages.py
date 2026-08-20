"""LLM-backed stages: wiki document generation, QA verbalization, and
the edge verifiability filter. All prompts are our own (clean-room);
semantics follow SearchGym (arXiv:2601.14615).
"""

import asyncio
import json
import random
import re

from experiments.searchgym_pipeline.schema import COMMA_FORMAT_TYPES

# ---------------------------------------------------------------------------
# LLM helper
# ---------------------------------------------------------------------------

_LOOP = None


def _persistent_loop():
    """One event loop for the whole pipeline process. The async httpx
    transport cannot survive asyncio.run()'s loop teardown across many
    calls ('Event loop is closed' on close callbacks)."""
    global _LOOP
    if _LOOP is None or _LOOP.is_closed():
        _LOOP = asyncio.new_event_loop()
    return _LOOP


def run_on_loop(coro):
    return _persistent_loop().run_until_complete(coro)


def _llm(client, system, user, json_mode=False):
    from search_harness.llm import Message

    async def _call():
        response = await client.chat(
            messages=[Message.system(system), Message.user(user)],
            response_format={"type": "json_object"} if json_mode else None,
        )
        return response.content

    return run_on_loop(_call())


# ---------------------------------------------------------------------------
# Wiki documents
# ---------------------------------------------------------------------------

WIKI_SYSTEM = (
    "You write encyclopedic articles for a fictional wiki. Follow the rules exactly: "
    "the abstract may ONLY restate the listed abstract facts; the body may add plausible "
    "generic detail (context, wording) but must not invent new names, dates, numbers or "
    "relationships; never use the words fictional, imaginary or fake; write plainly."
)


def format_core_facts(node):
    lines = []
    for attr_name, attr_value in node["attributes"].items():
        if "node_id" in attr_value:
            lines.append(f"- {attr_name}: {attr_value['name']} ({attr_value['type']})")
        else:
            lines.append(f"- {attr_name}: {attr_value['name']} ({attr_value['type']})")
    return "\n".join(lines)


def format_abstract_facts(node):
    lines = []
    for attr_name in sorted(node["attributes_in_abstracts"]):
        attr_value = node["attributes"].get(attr_name)
        if attr_value is None:
            continue
        if "node_id" in attr_value:
            lines.append(f"- {attr_name}: {attr_value['name']}")
        else:
            lines.append(f"- {attr_name}: {attr_value['name']}")
    return "\n".join(lines)


def generate_wiki_doc(node, client):
    user = (
        f"Entity: {node['name']} (type: {node['node_type']})\n\n"
        f"All known facts:\n{format_core_facts(node)}\n\n"
        f"Facts the abstract may use:\n{format_abstract_facts(node)}\n\n"
        'Reply with JSON: {"abstract": "<1-2 sentence summary using only the abstract facts>", '
        '"content": "<plain-text article of 250-350 words covering all known facts>"}'
    )
    raw = _llm(client, WIKI_SYSTEM, user, json_mode=True)
    data = json.loads(raw)
    return {
        "abstract": str(data.get("abstract", "")).strip(),
        "content": str(data.get("content", "")).strip(),
    }


# ---------------------------------------------------------------------------
# QA verbalization (simple)
# ---------------------------------------------------------------------------

QA_SYSTEM = (
    "You design questions for a knowledge-graph QA benchmark. Rules: the question must "
    "start from the start entity, follow the path in order, never reveal the answer or "
    "intermediate entities, use specific phrasing (no 'what/where is X' placeholders), "
    "and be answerable from the given facts alone. Reply with the question only."
)


def format_facts_string(path):
    parts = []
    for edge in path["detailed_path"]:
        rel = edge["edge_type"].replace("_", " ")
        parts.append(f"({edge['source_name']} ({edge['source_type']})) --[{rel}]--> ({edge['target_name']} ({edge['target_type']}))")
    return "\n".join(parts)


def _comma_format(answer, answer_type):
    if answer_type in COMMA_FORMAT_TYPES:
        try:
            value = int(answer)
            if abs(value) >= 10000:
                return f"{value:,}"
        except (TypeError, ValueError):
            pass
    return str(answer)


def verbalize_simple_qa(path, client, *, style=None):
    """One question for a simple path; style in {instruction, scenario, direct}."""
    facts = format_facts_string(path)
    intermediate = " -> ".join(
        e["target_name"] for e in path["detailed_path"][:-1]
    ) or "(none)"
    if style == "instruction":
        user = (
            f"Path type: {path['path_type']}.\nFacts:\n{facts}\n\n"
            f"Intermediate entities: {intermediate}\n"
            f"Start entity: {path['detailed_path'][0]['source_name']}\n"
            f"Answer type: {path['answer_type']}\n\n"
            'Write ONE question in the style "Please find the ..." that requires '
            "following the whole path and whose answer is of the given type."
        )
    elif style == "scenario":
        user = (
            f"Facts:\n{facts}\n\n"
            f"Intermediate entities: {intermediate}\n"
            f"Start entity: {path['detailed_path'][0]['source_name']}\n"
            f"Answer type: {path['answer_type']}\n\n"
            "Embed the question in a short realistic scenario (e.g. someone updating a "
            "profile, planning a trip, writing a report). Reply with the question only."
        )
    else:
        user = (
            f"Facts:\n{facts}\n\n"
            f"Intermediate entities: {intermediate}\n"
            f"Start entity: {path['detailed_path'][0]['source_name']}\n"
            f"Answer type: {path['answer_type']}\n\n"
            "Write ONE specific question that requires following the whole path. "
            "Reply with the question only."
        )
    question = _llm(client, QA_SYSTEM, user).strip()
    if question.upper() == "API ERROR":
        raise RuntimeError("LLM returned API Error for simple QA")
    return question


# ---------------------------------------------------------------------------
# QA verbalization (complex)
# ---------------------------------------------------------------------------

COMPLEX_QA_SYSTEM = (
    "You combine sub-questions of a multi-part QA benchmark. Follow the instructions exactly."
)


def verbalize_combo_q2(record, client):
    """Rephrase Q2 to depend on Q1's answer (combo questions)."""
    q1, q2 = record["sub_questions"]
    a1, a2 = record["answers"]
    user = (
        f"Question 1: {q1}\nAnswer 1: {a1}\n\n"
        f"Question 2: {q2}\nAnswer 2: {a2}\n\n"
        "Rewrite Question 2 so that it depends on Answer 1 (e.g. refers to 'the entity "
        "found in Question 1'), keeping its meaning. Reply with the rewritten question only."
    )
    return _llm(client, COMPLEX_QA_SYSTEM, user).strip()


def verbalize_parallel_numerical(record, client, question_type):
    """LLM sum/difference question over two sub-answers (JSON, verified by caller)."""
    q1, q2 = record["sub_questions"]
    op_word = "sum" if question_type == "sum" else "absolute difference"
    user = (
        f"Question 1: {q1}\nQuestion 2: {q2}\n\n"
        f'Write a third question asking for the {op_word} of the numerical answers of '
        f"Question 1 and Question 2. Reply with JSON: {{\"Question\": \"...\", \"Answer\": <number>}}"
    )
    raw = _llm(client, COMPLEX_QA_SYSTEM, user, json_mode=True)
    try:
        data = json.loads(raw)
        return str(data.get("Question", "")).strip(), data.get("Answer")
    except json.JSONDecodeError:
        return None, None


# ---------------------------------------------------------------------------
# Verifiability filter
# ---------------------------------------------------------------------------


async def _meili_search_async(engine, query, topk):
    from search_harness.engines.schemas import SearchPayload

    return await engine.search(SearchPayload(query=query, max_results=topk))


def _edge_queries(edge):
    rel_words = edge["edge_type"].replace("_", " ")
    return [
        f"{edge['source_name']} {rel_words} {edge['target_name']}",
        f"{edge['source_name']}",
        f"{edge['target_name']} {rel_words}",
    ]


def filter_edges_by_retrievability(edges, engine, wiki_docs, topk=5, threshold=0.5):
    """Keep edges that are reliably answerable from the indexed corpus.

    For entity-target edges, a query is successful when it surfaces the
    target entity's page; for literal-target edges (the value lives inside
    the source entity's document), success = the source page is found.
    An edge survives when the success fraction is >= threshold.
    """
    id2title = {doc["id"]: doc["title"] for doc in wiki_docs}
    title_set = set(id2title.values())

    def _target_title(edge):
        if edge["target_id"] in id2title:
            return id2title[edge["target_id"]]
        if edge["target_name"] in title_set:
            return edge["target_name"]
        return None

    kept = []
    dropped = 0
    for edge in edges:
        queries = _edge_queries(edge)
        target_title = _target_title(edge)
        source_title = id2title.get(edge["source_id"])
        hits = 0
        for query in queries:
            results = run_on_loop(_meili_search_async(engine, query, topk))
            titles = {r.title for r in results}
            if target_title is not None:
                hits += 1 if target_title in titles else 0
            else:
                # literal target: the source document carries the value
                hits += 1 if (source_title in titles) else 0
        if hits / len(queries) >= threshold:
            kept.append(edge)
        else:
            dropped += 1
    return kept, dropped
