"""SearchGym-style mini-wiki pipeline orchestrator (clean-room).

Stages: names -> nodes -> edges -> wiki docs (+ Meilisearch index) ->
verifiability filter -> simple paths -> complex paths -> QA verbalization
-> stage1/stage2 jsonl + wiki_with_urls.json.

Usage:
    python -m experiments.searchgym_pipeline.pipeline \
        --scale tiny --output-dir $BASE/data/searchgym_generated \
        [--llm-base-url ... --llm-api-key ... --llm-model ...]

Without an LLM the programmatic stages still run (useful for tests);
wiki/QA stages require a working OpenAI-compatible endpoint (defaults to
DeepSeek with HARNESS_LLM_API_KEY from .env).
"""

import argparse
import asyncio
import json
import os
import random
from pathlib import Path

import httpx

from experiments.searchgym_pipeline import complex_paths, edges, llm_stages, names, nodes, paths

SCALES = {
    "tiny": {"country": 4, "city": 6, "university": 3, "company": 3, "person": 12},
    "small": {"country": 20, "city": 40, "university": 20, "company": 20, "person": 100},
    "full": {"country": 200, "city": 400, "university": 200, "company": 200, "person": 2000},
}

# per-hop path quotas for the access and no-access classes
PATH_QUOTAS = {
    "tiny": {1: 8, 2: 6, 3: 4},
    "small": {1: 100, 2: 80, 3: 60, 4: 40},
    "full": {1: 6000, 2: 5000, 3: 5000, 4: 5000, 5: 5000, 6: 5000},
}

COMPLEX_QUOTAS = {
    "tiny": {"parallel": {"ss": 3, "sm": 3, "mm": 2}, "combo": {4: 2, 5: 2}},
    "small": {"parallel": {"ss": 50, "sm": 50, "mm": 50}, "combo": {4: 20, 5: 20, 6: 20}},
    "full": {
        "parallel": {"ss": 1000, "sm": 1000, "mm": 1000},
        "combo": {7: 1000, 8: 1000, 9: 1000, 10: 1000, 11: 1000, 12: 1000},
    },
}

SYNTHETIC_DOMAINS = [
    "web.content.provider", "data.storage.net", "info.retriever.org", "docs.repository.local",
    "digital.archive.io", "global.resource.info", "the-public-index.com", "secure.records.vault",
    "universal.asset.host", "query.service.online", "shared.data.center", "virtual.document.store",
    "main.data-source.net", "primary.info.gateway",
]
URL_SEGMENTS = ["articles", "documents", "pages", "entries"]


def _make_llm_client(args):
    """OpenAI-compatible client from args/env (HARNESS_LLM_*)."""
    api_key = args.llm_api_key or os.environ.get("HARNESS_LLM_API_KEY")
    if not api_key:
        # try the repo .env
        env_file = Path(__file__).resolve().parent.parent.parent / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped.startswith("HARNESS_LLM_API_KEY="):
                    api_key = stripped.split("=", 1)[1].strip() or None
                    break
    if not api_key:
        return None
    from search_harness.llm import ChatCompletionsClient

    return ChatCompletionsClient(
        api_key=api_key,
        base_url=(
            args.llm_base_url
            or os.environ.get("HARNESS_LLM_BASE_URL")
            or "https://api.deepseek.com"
        ),
        model=args.llm_model or os.environ.get("HARNESS_LLM_MODEL") or "deepseek-flash",
        timeout=120.0,
    )


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _assign_urls(wiki_docs, seed=42):
    rng = random.Random(seed)
    out = []
    for doc in wiki_docs:
        title = doc["title"].replace(" ", "_")
        url = f"{rng.choice(['http', 'https'])}://{rng.choice(SYNTHETIC_DOMAINS)}/{rng.choice(URL_SEGMENTS)}/{title}"
        out.append({**doc, "url": url})
    return out


async def _push_to_meilisearch(docs, meili_url, api_key, index_name):
    async with httpx.AsyncClient(timeout=120.0) as client:
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        # create index (ignore exists)
        await client.post(f"{meili_url}/indexes", headers=headers, json={"uid": index_name, "primaryKey": "id"})
        await client.put(
            f"{meili_url}/indexes/{index_name}/settings/filterable-attributes",
            headers=headers,
            json=["url"],
        )
        response = await client.post(
            f"{meili_url}/indexes/{index_name}/documents", headers=headers, json=docs
        )
        response.raise_for_status()


def run_pipeline(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = args.seed
    quantities = SCALES[args.scale]
    client = _make_llm_client(args)

    # ---- names ----
    names_path = output_dir / "names.json"
    if names_path.exists():
        names_by_type = json.loads(names_path.read_text())
    else:
        names_by_type = names.generate_all_names(quantities, seed=seed, client=client)
        names_path.write_text(json.dumps(names_by_type, ensure_ascii=False, indent=2))

    # ---- nodes ----
    nodes_path = output_dir / "nodes.json"
    if nodes_path.exists():
        nodes_by_type = json.loads(nodes_path.read_text())
    else:
        nodes_by_type = nodes.build_all_nodes(quantities, names_by_type, seed=seed)
        nodes_path.write_text(json.dumps(nodes_by_type, ensure_ascii=False, indent=2))
    complex_paths._register_nodes(nodes_by_type)

    # ---- edges ----
    edges_path = output_dir / "edges.json"
    if edges_path.exists():
        edge_data = json.loads(edges_path.read_text())
    else:
        edge_data = edges.build_edges(nodes_by_type)
        edges_path.write_text(json.dumps(edge_data, ensure_ascii=False))

    # ---- wiki docs (LLM) ----
    wiki_path = output_dir / "wiki.json"
    all_nodes = [n for group in nodes_by_type.values() for n in group]
    if wiki_path.exists():
        wiki_docs = json.loads(wiki_path.read_text())
    else:
        if client is None:
            raise SystemExit("wiki 阶段需要 LLM：设置 HARNESS_LLM_API_KEY（.env）或 --llm-api-key")
        wiki_docs = []
        for i, node in enumerate(all_nodes):
            doc = llm_stages.generate_wiki_doc(node, client)
            record = {
                "id": node["node_id"],
                "title": node["name"],
                "abstract": doc["abstract"],
                "content": doc["content"],
                "abstract_attributes": sorted(node["attributes_in_abstracts"]),
            }
            wiki_docs.append(record)
            if (i + 1) % 10 == 0:
                print(f"[pipeline] wiki {i + 1}/{len(all_nodes)}")
        wiki_path.write_text(json.dumps(wiki_docs, ensure_ascii=False, indent=2))

    # ---- verifiability filter (needs the corpus indexed) ----
    verified_path = output_dir / "edges_verified.json"
    if verified_path.exists():
        usable_edges = json.loads(verified_path.read_text())
    else:
        wiki_with_urls = _assign_urls(wiki_docs, seed=seed)
        asyncio.run(
            _push_to_meilisearch(
                wiki_with_urls, args.meili_url, args.meili_api_key, args.meili_index
            )
        )
        from search_harness.engines.search.meilisearch import MeiliSearchEngine

        engine = MeiliSearchEngine(
            base_url=args.meili_url, api_key=args.meili_api_key, index_name=args.meili_index
        )
        kept, dropped = llm_stages.filter_edges_by_retrievability(
            edge_data["forward"], engine, wiki_docs, topk=args.verify_topk, threshold=args.verify_threshold
        )
        print(f"[pipeline] verifiability filter: {len(kept)} kept / {dropped} dropped")
        verified_path.write_text(json.dumps(kept, ensure_ascii=False))
        usable_edges = kept

    # ---- simple paths ----
    paths_path = output_dir / "paths.json"
    if paths_path.exists():
        simple_paths = json.loads(paths_path.read_text())
    else:
        simple_paths = paths.build_paths(usable_edges, PATH_QUOTAS[args.scale], seed=seed)
        paths_path.write_text(json.dumps(simple_paths, ensure_ascii=False, indent=2))

    # ---- complex paths ----
    complex_path = output_dir / "complex_paths.json"
    if complex_path.exists():
        complex_results = json.loads(complex_path.read_text())
    else:
        complex_results = complex_paths.build_complex_paths(
            simple_paths, COMPLEX_QUOTAS[args.scale], seed=seed
        )
        complex_path.write_text(json.dumps(complex_results, ensure_ascii=False, indent=2))

    # ---- QA verbalization ----
    stage1_path = output_dir / "stage1_train.jsonl"
    stage2_path = output_dir / "stage2_train.jsonl"
    if stage1_path.exists() and stage2_path.exists():
        print("[pipeline] QA outputs exist; skipping verbalization")
    else:
        if client is None:
            raise SystemExit("QA 阶段需要 LLM：设置 HARNESS_LLM_API_KEY（.env）或 --llm-api-key")
        rng = random.Random(seed)
        simple_qa = []
        for i, path in enumerate(simple_paths):
            style = rng.choice(["instruction", "scenario", "direct"])
            try:
                question = llm_stages.verbalize_simple_qa(path, client, style=style)
            except Exception as exc:
                print(f"[pipeline] QA failed for {path['path_id']}: {exc}; skipping")
                continue
            simple_qa.append(
                {
                    "id": path["path_id"],
                    "path_id": path["path_id"],
                    "path_type": path["path_type"],
                    "path_length": path["path_length"],
                    "question": question,
                    "answer": llm_stages._comma_format(path["answer"], path["answer_type"]),
                    "answer_type": path["answer_type"],
                    "path_description": path["path_description"],
                    "path_edges": path["path_edges"],
                    "detailed_path": path["detailed_path"],
                    "template_used": f"simple_qa_{style}_template",
                    "source": "searchgym-pipeline",
                }
            )
            if (i + 1) % 20 == 0:
                print(f"[pipeline] simple QA {i + 1}/{len(simple_paths)}")
        _write_jsonl(stage1_path, simple_qa)

        # complex QA: rule-based where possible, LLM only for combo/numerical
        complex_qa = []
        for cls, records in complex_results.items():
            for record in records:
                sub_questions = []
                for path_id in record["original_path_ids"]:
                    match = next((r for r in simple_qa if r["path_id"] == path_id), None)
                    sub_questions.append(match["question"] if match else "")
                if cls == "parallel_diff_type":
                    question = f"Q1: {sub_questions[0]}\nQ2: {sub_questions[1]}\n\nPlease Answer both questions."
                    answer = ", ".join(
                        llm_stages._comma_format(a, t)
                        for a, t in zip(record["answers"], record["answer_type"], strict=False)
                    )
                elif cls == "parallel_same_type_entity":
                    attr = record["same_numerical_attribute"][0].replace("_", " ")
                    q3 = f"What is the sum of the {attr} of the answer to Q1 and the {attr} of the answer to Q2?"
                    question = (
                        f"Q1: {sub_questions[0]}\nQ2: {sub_questions[1]}\nQ3: {q3}\n\n"
                        "You must answer Q1 and Q2 first, then answer Q3. Your final response should only be the numerical answer to Q3."
                    )
                    v1, v2 = record["same_numerical_attribute_value"]
                    answer = str(v1 + v2)
                elif cls == "parallel_same_type_numerical":
                    # deterministic variant: rule-based sum/difference (no LLM flakiness)
                    q_type = rng.choice(["sum", "difference"])
                    op_word = "sum" if q_type == "sum" else "absolute difference"
                    q3 = f"What is the {op_word} of the numerical answers of Q1 and Q2?"
                    question = (
                        f"Q1: {sub_questions[0]}\nQ2: {sub_questions[1]}\nQ3: {q3}\n\n"
                        "You must answer Q1 and Q2 first, then answer Q3. Your final response should only be the numerical answer to Q3."
                    )
                    try:
                        a1, a2 = int(record["answers"][0].replace(",", "")), int(record["answers"][1].replace(",", ""))
                        answer = str(a1 + a2 if q_type == "sum" else abs(a1 - a2))
                    except ValueError:
                        continue
                elif cls == "combo":
                    try:
                        rephrased = llm_stages.verbalize_combo_q2(
                            {"sub_questions": sub_questions, "answers": record["answers"]}, client
                        )
                    except Exception:
                        continue
                    question = (
                        f"Q1: {sub_questions[0]}\nQ2: {rephrased}\n\n"
                        "Please solve this step-by-step problem. You must answer Q1 first, then use Q1's "
                        "answer to solve Q2. Your final response should only be the answer to Q2."
                    )
                    answer = record["answers"][1]
                else:
                    continue
                complex_qa.append(
                    {
                        "id": record["path_id"],
                        "path_id": record["path_id"],
                        "path_type": record["path_type"],
                        "path_length": len(record["path_edges"][0]) + len(record["path_edges"][1])
                        if isinstance(record["path_edges"][0], list) else 0,
                        "question": question,
                        "answer": answer,
                        "answer_type": record.get("answer_type", record.get("answer_types")),
                        "path_description": record["path_description"],
                        "path_edges": record["path_edges"],
                        "source": "searchgym-pipeline",
                    }
                )
        _write_jsonl(stage2_path, complex_qa)

    # ---- final corpus with urls ----
    wiki_urls_path = output_dir / "wiki_with_urls.json"
    if not wiki_urls_path.exists():
        wiki_urls_path.write_text(
            json.dumps(_assign_urls(wiki_docs, seed=seed), ensure_ascii=False, indent=2)
        )

    print(f"[pipeline] done -> {output_dir}")
    print(f"  wiki: {len(wiki_docs)} docs | edges: {len(usable_edges)} verified | "
          f"simple paths: {len(simple_paths)} | stage1: {stage1_path} | stage2: {stage2_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=list(SCALES), default="tiny")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-base-url", default=None)
    parser.add_argument("--llm-api-key", default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--meili-url", default="http://127.0.0.1:7700")
    parser.add_argument("--meili-api-key", default="aSampleMasterKey")
    parser.add_argument("--meili-index", default="wiki_searchgym_generated")
    parser.add_argument("--verify-topk", type=int, default=5)
    parser.add_argument("--verify-threshold", type=float, default=0.5)
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
