"""Custom slime generate + reward functions for SearchGym-style training.

Faithful port of SearchGym's action loop (JIA-Lab-research/SearchGym,
``SearchGym/train/search_agent.py`` + ``utils/search_tool.py``) onto the
harness's local search engines:

- actions: ``<search> query </search>`` (abstract + synthetic url) and
  ``<access> url </access>`` (full document) against the local
  Meilisearch corpus — zero web-API cost;
- observation format matches SearchGym's ``[Doc k](url):`` /
  ``>>>> Page n >>>>`` blocks, followed by ``<think>``;
- reward: SearchGym token-level F1 between the last ``<answer>`` and the
  gold answer (``experiments/rewards.searchgym_f1_score``).

Wired into slime via::

    --custom-generate-function-path slime_generate_searchgym.generate
    --custom-rm-path slime_generate_searchgym.reward_func
"""

import logging
import os
import re

from slime.rollout.sglang_rollout import GenerateState
from slime.utils.http_utils import post
from slime.utils.types import Sample

from experiments.rewards import searchgym_f1_score
from search_harness.engines.crawl.meilisearch import MeiliCrawlEngine
from search_harness.engines.search.meilisearch import MeiliSearchEngine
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

SEARCHGYM_CONFIGS = {
    "max_turns": 16,
    "topk": 5,
    "page_chunk_chars": 25000,
    "max_page_chunks": 10,
    "meili": {
        "base_url": os.environ.get("MEILISEARCH_URL", "http://127.0.0.1:7700"),
        "api_key": os.environ.get("MEILISEARCH_API_KEY", "aSampleMasterKey"),
        "index_name": os.environ.get("MEILISEARCH_INDEX", "wiki"),
    },
    "return_logprob": True,
}

# SearchGym's instruction set, restructured for the chat-template flow
# (their original embeds "User: {question} ... Assistant: <think>" in one
# string; here the system prompt carries the rules and "<think>" is
# prepended to the first generation by generate()).
SEARCHGYM_SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant answers it. "
    "The Assistant analyzes the given question and information in the mind, retains important relevant "
    "information, calls a search engine to find necessary information, accesses web pages with certain urls, "
    "and provides the user with the answer. The Assistant conducts search by <search> query </search>, "
    "access certain url by <access> url </access>, and the top search results and url page will be returned "
    "between <information> and </information>. Note that abstracts or snippets in search results may not "
    "fully represent the actual content of the document. If the Assistant suspects potential relevance "
    "despite abstract mismatch, it should access the URL to verify the content. The reasoning processes are "
    "enclosed within <think> </think>. Finally, the Assistant provides answer inside <answer> and </answer>, "
    "i.e. <answer> answer here </answer>. If there are multiple queries, ensure all answers are enclosed "
    "within <answer> </answer>, separated with comma. Note that when the Assistant finds the question is "
    "invalid, e.g. no answer could match all information in the question, the Assistant replies with "
    "'<answer> the question is invalid. </answer>'. "
    "The language of your answer should align with the question."
)

_STOP_TAGS = ["</search>", "</access>", "</answer>", "</think>"]

_engine = None
_crawl_engine = None


def _engines():
    global _engine, _crawl_engine
    if _engine is None:
        _engine = MeiliSearchEngine(**SEARCHGYM_CONFIGS["meili"])
        _crawl_engine = MeiliCrawlEngine(_engine)
    return _engine, _crawl_engine


async def _search_observation(query: str) -> str:
    engine, _ = _engines()
    from search_harness.engines.schemas import SearchPayload

    results = await engine.search(SearchPayload(query=query, max_results=SEARCHGYM_CONFIGS["topk"]))
    if not results:
        return "<information>\nNo search results are found.\n</information>"
    blocks = [
        f"[Doc {r.index + 1}]({r.url}):\n{(r.snippet or '')[:5000]}"
        for r in results
    ]
    return "<information>\n" + "\n\n".join(blocks) + "\n</information>"


async def _access_observation(url: str) -> str:
    _, crawl = _engines()
    page = (await crawl.extract(url)).content
    if not page:
        return "<information>\nNo More Information is Found for this URL.\n</information>"
    page = page[:250000]
    blocks = []
    while page and len(blocks) < SEARCHGYM_CONFIGS["max_page_chunks"]:
        chunk, page = page[: SEARCHGYM_CONFIGS["page_chunk_chars"]], page[SEARCHGYM_CONFIGS["page_chunk_chars"] :]
        blocks.append(f"<information>\n>>>> Page {len(blocks) + 1} >>>>\n\n{chunk}\n</information>")
    return "\n".join(blocks)


def _parse_action(text: str):
    """Return (action, content) for the last matched action tag."""
    for pattern in [r"<search>(.*?)</search>", r"<access>(.*?)</access>", r"<answer>(.*?)</answer>"]:
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            tag = pattern.split(">")[0][1:]
            return tag, matches[-1].strip()
    return None, None


async def generate(args, sample: Sample, sampling_params) -> Sample:
    assert not args.partial_rollout, "Partial rollout is not supported for this function at the moment."

    state = GenerateState(args)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    # 训练 trace：每个策略回合记录进 harness 标准轨迹（含 call_range 归因）；
    # logger 配置已在模块级完成（带防护）
    recorder = TurnRecorder()
    done = False
    truncated = False

    prompt_text = sample.prompt + "<think>"
    prompt_tokens_ids = state.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    sample.tokens = list(prompt_tokens_ids)
    sample.loss_mask = []
    response = ""
    response_token_ids = []
    loss_mask = []
    rollout_log_probs = [] if SEARCHGYM_CONFIGS["return_logprob"] else None
    sample.rollout_top_p_token_ids = None
    sample.rollout_top_p_token_offsets = None

    _existing_stop = sampling_params.get("stop") or []
    if isinstance(_existing_stop, str):
        _existing_stop = [_existing_stop]
    sampling_params = {**sampling_params, "stop": list(dict.fromkeys([*_existing_stop, *_STOP_TAGS]))}

    for _turn_idx in range(SEARCHGYM_CONFIGS["max_turns"]):
        payload = {
            "text": prompt_text + response,
            "sampling_params": sampling_params,
        }
        if SEARCHGYM_CONFIGS["return_logprob"]:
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

        if output["meta_info"]["finish_reason"]["type"] == "abort":
            sample.status = Sample.Status.ABORTED
            await emit_training_trace(
                recorder.finish({"turn": _turn_idx}, terminated=False)
            )
            return sample

        cur_response = output["text"]

        if SEARCHGYM_CONFIGS["return_logprob"]:
            if "output_token_logprobs" not in output["meta_info"]:
                raise RuntimeError("output_token_logprobs not found in output meta_info.")
            cur_response_token_ids = [item[1] for item in output["meta_info"]["output_token_logprobs"]]
            cur_response_log_probs = [item[0] for item in output["meta_info"]["output_token_logprobs"]]
        else:
            cur_response_token_ids = state.tokenizer(cur_response, add_special_tokens=False)["input_ids"]

        response += cur_response
        response_token_ids += cur_response_token_ids
        loss_mask += [1] * len(cur_response_token_ids)
        sample.append_response_tokens(
            args,
            tokens=cur_response_token_ids,
            log_probs=cur_response_log_probs if SEARCHGYM_CONFIGS["return_logprob"] else None,
            trainable=True,
            meta_info=output["meta_info"] if "output_token_logprobs" in output["meta_info"] else None,
        )
        if SEARCHGYM_CONFIGS["return_logprob"]:
            rollout_log_probs += cur_response_log_probs

        if output["meta_info"]["finish_reason"]["type"] == "length":
            truncated = True
            break

        action, content = _parse_action(cur_response)

        if action == "answer":
            done = True
            break

        # 停点分类（sglang finish_reason 序列化约定）：
        #   matched 为 int  = EOS/stop-token-id 命中 → 模型自然结束，不再续写
        #                     （旧逻辑把 EOS 当标签停点 continue，导致下一轮
        #                     在 EOS 后继续生成——"EOS 后续写"）
        #   matched 为 str  = stop 字符串命中（动作标签 / 用户配置 stop）
        matched = output["meta_info"]["finish_reason"].get("matched")
        if isinstance(matched, int):
            # 模型放弃且无 answer：结束循环，状态在收尾统一判定
            break

        if action == "search":
            next_obs = "\n\n" + await _search_observation(content) + "\n<think>\n"
        elif action == "access":
            next_obs = "\n\n" + await _access_observation(content) + "\n<think>\n"
        else:
            # 标签停点（如 </think>）但本回合无动作标签：继续生成
            continue

        obs_tokens_ids = state.tokenizer(next_obs, add_special_tokens=False)["input_ids"]
        response += next_obs
        response_token_ids += obs_tokens_ids
        loss_mask += [0] * len(obs_tokens_ids)
        sample.append_response_tokens(args, tokens=obs_tokens_ids, trainable=False)
        if SEARCHGYM_CONFIGS["return_logprob"]:
            rollout_log_probs += [0.0] * len(obs_tokens_ids)
            assert len(response_token_ids) == len(rollout_log_probs)
    else:
        # for 正常耗尽（所有退出路径都 break，走到这说明轮数上限）：未完成
        truncated = True

    sample.tokens = prompt_tokens_ids + response_token_ids
    sample.response_length = len(response_token_ids)
    sample.response = response
    sample.loss_mask = loss_mask
    sample.prompt = prompt_text

    # OPSD privileged view: teacher prompt = system + question + verified
    # solution (+ reasoning path) + "<think>", followed by the EXACT same
    # response tokens. Consumed by experiments/opsd.py — v1 sends it to the
    # self-teacher server, v2 packs it as the teacher batch entry.
    sample.teacher_tokens = None
    label = getattr(sample, "label", None)
    ground_truth = label.get("ground_truth") if isinstance(label, dict) else None
    if isinstance(ground_truth, dict) and ground_truth.get("question") and ground_truth.get("target"):
        from experiments.opsd import build_privileged_user_content

        teacher_messages = [
            {"role": "system", "content": SEARCHGYM_SYSTEM_PROMPT},
            {"role": "user", "content": build_privileged_user_content(
                ground_truth["question"],
                ", ".join(map(str, ground_truth["target"])),
                ground_truth.get("path_description"),
            )},
        ]
        teacher_prompt_text = (
            state.tokenizer.apply_chat_template(teacher_messages, tokenize=False, add_generation_prompt=True)
            + "<think>"
        )
        teacher_prompt_tokens = state.tokenizer(teacher_prompt_text, add_special_tokens=False)["input_ids"]
        sample.teacher_tokens = list(teacher_prompt_tokens) + response_token_ids

    if SEARCHGYM_CONFIGS["return_logprob"]:
        sample.rollout_log_probs = rollout_log_probs if rollout_log_probs else None

    # 状态与 trace 语义统一（旧逻辑按最后一次响应的 finish_reason 标状态：
    # 轮数耗尽时最后响应是 stop 也标 COMPLETED，与 trace terminated=False
    # 矛盾，出现"COMPLETED 且 trace 未完成"）：
    #   COMPLETED = 给出 <answer>（done）   ↔ trace terminated=True
    #   TRUNCATED = length / 轮数耗尽      ↔ trace truncated=True
    #   FAILED    = EOS 放弃且无 answer    ↔ trace 两 flag 皆 False
    if done:
        sample.status = Sample.Status.COMPLETED
    elif truncated:
        sample.status = Sample.Status.TRUNCATED
    else:
        sample.status = Sample.Status.FAILED

    # 训练 trace 发射：纯 JSON 行经 search_harness.trace logger 随 ray
    # 日志落盘，可用 read_trajectories(strict=False) 离线解析；
    # 带防护：发射失败只告警，绝不影响训练
    await emit_training_trace(
        recorder.finish(
            {"turns": _turn_idx + 1, "answer": response},
            terminated=done,
            truncated=truncated,
        )
    )

    return sample


def _extract_last_answer(text: str):
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if not matches:
        return None
    return matches[-1].strip()


async def reward_func(args, sample, **kwargs):
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")

    answer = _extract_last_answer(sample.response)
    if answer is None:
        return 0.0
    targets = sample.label["ground_truth"]["target"]
    return max(searchgym_f1_score(answer, str(gt)) for gt in targets)
