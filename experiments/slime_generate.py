"""Custom slime generate + reward functions for Search-R1 style training.

Adapted from THUDM/slime ``examples/search-r1/generate_with_search.py``
(which is itself adapted from Search-R1). Differences:

- search backend is serper.dev (Google Search API); key comes from the
  ``SERPER_API_KEY`` environment variable, no code change needed.
- reward scoring goes through :func:`experiments.rewards.compute_score_em`
  with explicit format shaping (the slime reference passes a
  ``format_score`` argument that its scorer never reads).

Wired into slime via::

    --custom-generate-function-path slime_generate.generate
    --custom-rm-path slime_generate.reward_func

The module is only importable inside the slime environment (it imports
``slime.*``), and the slime repo root + this repo root + ``src/`` must be
on PYTHONPATH (train.py sets these up in the ray runtime env).
"""

import asyncio
import logging
import os
import re

import httpx
from slime.rollout.sglang_rollout import GenerateState
from slime.utils.http_utils import post
from slime.utils.types import Sample

from experiments.rewards import compute_score_em
from search_harness.graph import (
    TurnRecorder,
    configure_trace_logging,
    emit_training_trace,
)

# 训练 trace 是旁路产物：所有胶水调用带防护，发射失败只告警，
# 绝不拖垮训练 rollout（LLM 算力远比一条 trace 贵）
try:
    configure_trace_logging()
except Exception:
    logging.getLogger(__name__).warning(
        "trace logger 配置失败（不影响训练）", exc_info=True
    )

SEARCH_R1_CONFIGS = {
    # ============== General ==============
    "max_turns": 2,
    "topk": 3,
    "search_concurrency": 256,
    # ============== serper.dev backend ==============
    "serper": {
        "api_key": os.environ.get("SERPER_API_KEY"),
        "snippet_only": True,  # snippets only (cheaper/faster than full pages)
        "proxy": None,
    },
    # ============== Log probability collection ==============
    "return_logprob": True,
    # ============== Reward shaping (read by compute_score_em) ==============
    "structure_format_score": 0.2,
    "final_format_score": 0.1,
    "retrieval_score": 0.1,
}

SERPER_SEARCH_URL = "https://google.serper.dev/search"
SEMAPHORE = asyncio.Semaphore(SEARCH_R1_CONFIGS["search_concurrency"])


def _passages2string(retrieval_result):
    """Format retrieval results into the ``<information>`` text.

    Works with the serper backend and anything else returning
    ``[{"document": {"contents": "<title>\\n<text>"}}]``.
    """
    format_reference = ""
    for idx, doc_item in enumerate(retrieval_result):
        content = doc_item["document"]["contents"]
        title = content.split("\n")[0]
        text = "\n".join(content.split("\n")[1:])
        format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"
    return format_reference


def parse_snippet(snippet: str) -> list:
    """Keep only snippet segments with >5 words (matches slime's
    google_search_server.py so search results format identically)."""
    segments = snippet.split("...")
    return [s.strip() for s in segments if len(s.strip().split()) > 5]


async def serper_search(query: str, topk: int) -> str:
    query = (query or "").strip()
    if not query:
        # the policy emitted an empty <search> content; feed back an empty
        # result block instead of crashing the rollout
        return _passages2string([{"document": {"contents": '"no results"\n(empty search query)'}}])
    config = SEARCH_R1_CONFIGS["serper"]
    payload = {"q": query, "num": min(topk, 10), "gl": "us", "hl": "en"}
    headers = {"X-API-KEY": config["api_key"], "Content-Type": "application/json"}
    async with httpx.AsyncClient(proxy=config["proxy"], timeout=30.0) as client:
        response = await client.post(SERPER_SEARCH_URL, json=payload, headers=headers)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError:
            print(f"[serper] HTTP {response.status_code} for query={query!r}: {response.text[:200]}", flush=True)
            raise
        data = response.json()

    results = []
    for item in data.get("organic", [])[:topk]:
        title = item.get("title", "")
        context = " ".join(parse_snippet(item.get("snippet", ""))) if config["snippet_only"] else item.get("link", "")
        if title != "" or context != "":
            title = "No title." if not title else title
            context = "No snippet available." if not context else context
            results.append({"document": {"contents": f'"{title}"\n{context}'}})
    if not results:
        results = [{"document": {"contents": '"no results"\n(no organic results for this query)'}}]
    return _passages2string(results)


# IMPORTANT: when collecting log probs, we must NOT postprocess the strings
# returned from sglang (re-tokenizing could misalign tokens/logps), so
# postprocess_responses is only used when return_logprob=False. In both cases
# we pass stop tags to the engine so generation stops at the tag boundary.
def postprocess_responses(resp: str) -> str:
    """Post-process response to ensure tag completeness.
    Only used when SEARCH_R1_CONFIGS["return_logprob"] is False."""
    return (
        resp.split("</search>")[0] + "</search>"
        if "</search>" in resp
        else resp.split("</answer>")[0] + "</answer>" if "</answer>" in resp else resp
    )


def postprocess_predictions(prediction: str):
    pattern = r"<(search|answer)>(.*?)</\1>"
    match = re.search(pattern, prediction, re.DOTALL)
    if match:
        content = match.group(2).strip()  # Return only the content inside the tags
        action = match.group(1)
    else:
        content = ""
        action = None
    return action, content


async def execute_predictions(prediction: str) -> str:
    action, content = postprocess_predictions(prediction)

    if action == "search":
        async with SEMAPHORE:
            search_results = await serper_search(content, SEARCH_R1_CONFIGS["topk"])
        next_obs = f"\n\n<information>{search_results.strip()}</information>\n\n"
        done = False
    elif action == "answer":
        next_obs = ""
        done = True
    else:
        next_obs = "\nMy previous action is invalid. \
If I want to search, I should put the query between <search> and </search>. \
If I want to give the final answer, I should put the answer between <answer> and </answer>. Let me try again.\n"
        done = False

    return next_obs, done


async def generate(args, sample: Sample, sampling_params) -> Sample:
    assert not args.partial_rollout, "Partial rollout is not supported for this function at the moment."

    state = GenerateState(args)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    # 训练 trace：每个策略回合记录进 harness 标准轨迹（含 call_range 归因）；
    # logger 配置已在模块级完成（带防护）
    recorder = TurnRecorder()
    done = False
    truncated = False

    prompt_text = sample.prompt
    prompt_tokens_ids = state.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    sample.tokens = list(prompt_tokens_ids)
    sample.loss_mask = []
    response = ""
    response_token_ids = []
    loss_mask = []
    rollout_log_probs = [] if SEARCH_R1_CONFIGS["return_logprob"] else None
    sample.rollout_top_p_token_ids = None
    sample.rollout_top_p_token_offsets = None

    # Stop the inference engine at the tool/answer boundary so token/logp
    # stay aligned (trailing junk after </search>/</answer> would be trained
    # on with loss_mask=1 and break the format reward). slime already sets
    # no_stop_trim=True, so the closing tag is kept in the output.
    _stop_tags = ["</search>", "</answer>"]
    _existing_stop = sampling_params.get("stop") or []
    if isinstance(_existing_stop, str):
        _existing_stop = [_existing_stop]
    sampling_params = {**sampling_params, "stop": list(dict.fromkeys([*_existing_stop, *_stop_tags]))}

    for _turn_idx in range(SEARCH_R1_CONFIGS["max_turns"]):
        payload = {
            "text": prompt_text + response,
            "sampling_params": sampling_params,
        }
        if SEARCH_R1_CONFIGS["return_logprob"]:
            payload["return_logprob"] = True

        output = await post(url, payload)

        # 回合记录：prompt 为该回合发送的完整请求文本（含累积响应与观察），
        # 折叠时 prompt 侧 token 与推理端严格对齐；带防护，失败不影响训练
        try:
            recorder.record_turn({"prompt": payload["text"], "turn": _turn_idx}, output)
        except Exception:
            logging.getLogger(__name__).warning(
                "回合 trace 记录失败（不影响训练）", exc_info=True
            )

        # abort
        if output["meta_info"]["finish_reason"]["type"] == "abort":
            sample.status = Sample.Status.ABORTED
            await emit_training_trace(
                recorder.finish({"turn": _turn_idx}, terminated=False)
            )
            return sample

        cur_response = output["text"]

        if SEARCH_R1_CONFIGS["return_logprob"]:
            if "output_token_logprobs" not in output["meta_info"]:
                raise RuntimeError(
                    "output_token_logprobs not found in output meta_info. "
                    "Make sure 'return_logprob': True is set in the payload."
                )
            # [[log_prob, token_id, ...], ...] — keeps tokens and logps aligned
            cur_response_token_ids = [item[1] for item in output["meta_info"]["output_token_logprobs"]]
            cur_response_log_probs = [item[0] for item in output["meta_info"]["output_token_logprobs"]]
        else:
            cur_response = postprocess_responses(cur_response)
            cur_response_token_ids = state.tokenizer(cur_response, add_special_tokens=False)["input_ids"]

        response += cur_response
        response_token_ids += cur_response_token_ids
        loss_mask += [1] * len(cur_response_token_ids)
        sample.append_response_tokens(
            args,
            tokens=cur_response_token_ids,
            log_probs=cur_response_log_probs if SEARCH_R1_CONFIGS["return_logprob"] else None,
            trainable=True,
            meta_info=output["meta_info"] if "output_token_logprobs" in output["meta_info"] else None,
        )

        if SEARCH_R1_CONFIGS["return_logprob"]:
            rollout_log_probs += cur_response_log_probs

        if output["meta_info"]["finish_reason"]["type"] == "length":
            truncated = True
            break

        next_obs, done = await execute_predictions(cur_response)
        if done:
            break

        assert next_obs != "", "Next observation should not be empty."
        obs_tokens_ids = state.tokenizer(next_obs, add_special_tokens=False)["input_ids"]
        response += next_obs
        response_token_ids += obs_tokens_ids
        loss_mask += [0] * len(obs_tokens_ids)
        sample.append_response_tokens(args, tokens=obs_tokens_ids, trainable=False)

        if SEARCH_R1_CONFIGS["return_logprob"]:
            rollout_log_probs += [0.0] * len(obs_tokens_ids)
            assert len(response_token_ids) == len(
                rollout_log_probs
            ), f"Token/logp length mismatch: {len(response_token_ids)} tokens vs {len(rollout_log_probs)} logps"

    sample.tokens = prompt_tokens_ids + response_token_ids
    sample.response_length = len(response_token_ids)
    sample.response = response
    sample.loss_mask = loss_mask
    sample.prompt = prompt_text

    if SEARCH_R1_CONFIGS["return_logprob"]:
        sample.rollout_log_probs = rollout_log_probs if rollout_log_probs else None

    match output["meta_info"]["finish_reason"]["type"]:
        case "length":
            sample.status = Sample.Status.TRUNCATED
        case "abort":
            sample.status = Sample.Status.ABORTED
        case "stop":
            sample.status = Sample.Status.COMPLETED

    # 训练 trace 发射：纯 JSON 行经 search_harness.trace logger 随 ray
    # 日志落盘，可用 read_trajectories(strict=False) 离线解析；
    # 带防护：发射失败只告警，绝不影响训练
    truncated = truncated or not done
    await emit_training_trace(
        recorder.finish(
            {"turns": _turn_idx + 1, "answer": response},
            terminated=done,
            truncated=truncated,
        )
    )

    return sample


async def reward_func(args, sample, **kwargs):
    """The reward function for retrieval-based question answering."""
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")

    if not SEARCH_R1_CONFIGS["serper"]["api_key"]:
        raise RuntimeError("SERPER_API_KEY is not set; serper.dev search will fail.")

    return compute_score_em(
        solution_str=sample.prompt + sample.response,
        ground_truth=sample.label["ground_truth"],
        structure_format_score=SEARCH_R1_CONFIGS["structure_format_score"],
        final_format_score=SEARCH_R1_CONFIGS["final_format_score"],
        retrieval_score=SEARCH_R1_CONFIGS["retrieval_score"],
    )
