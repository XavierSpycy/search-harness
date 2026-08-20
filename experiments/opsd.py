"""OPSD (On-Policy Self-Distillation, arXiv:2601.18734) hooks for slime.

OPSD trains a single model as both student and teacher, distinguished by
context: the student sees only the question; the teacher additionally sees
the verified solution (privileged context). Per-token distribution matching
happens along the student's OWN rollouts, with gradients flowing only
through the student's logits. No RL task reward is required (pure
distillation; 1 rollout per problem).

This module provides two slime-native variants:

v1 — sampled-token reverse KL (the paper's "tinker loss" ablation), built
    on slime's OPD plumbing: the rollout sends the privileged-view tokens
    (``sample.teacher_tokens``) to an external SGLang server running the
    SAME initial checkpoint (a naturally fixed teacher); the custom
    advantage function applies ``λ · clip(logp_s − logp_t)`` per token.
    Our extension over the paper's tinker variant: symmetric per-token
    clipping (the paper notes the un-clipped variant "could be unstable").

    Wired via::

        --custom-generate-function-path slime_generate_searchgym.generate
        --custom-rm-path opsd.reward_func
        --custom-reward-post-process-path opsd.post_process_rewards
        --custom-advantage-function-path opsd.clipped_grpo_opd_advantage
        --rm-url http://127.0.0.1:13141/generate
        --opd-kl-coef 1.0

    (``--use-opd`` must NOT be set: the built-in penalty would be applied
    twice on top of ours.)

v2 — full-vocabulary generalized JSD (the paper's main objective), built
    on slime's custom loss hook: ``convert_samples_to_train_data`` expands
    each rollout sample into TWO batch entries (student view + teacher
    view) under the standard ``tokens`` key — interleaved, sharing a
    rollout id, so a single Megatron forward yields both logit streams.
    ``opsd_custom_loss`` pairs them by position (even index = student, odd
    = teacher), detaches the teacher side, and computes the β-mixture JSD
    with per-token clipping.

    Wired via::

        --custom-convert-samples-to-train-data-path opsd.convert_samples_to_train_data
        --loss-type custom_loss
        --custom-loss-function-path opsd.opsd_custom_loss
        --micro-batch-size 4        # fixed EVEN size: pairs never straddle a micro-batch

    Constraints: CP=1 and DP=1 (pairing is positional); the teacher is the
    moving (dynamic) policy — the paper's fixed teacher (step-0 weights)
    would need a slime fork to expose ref-model logits and is not
    implemented here.

Custom knobs come from env vars (slime's parser drops unknown CLI flags):

    OPSD_TINKER_CLIP      v1 per-token symmetric clip on the reverse-KL term
                          (default 0.05; 0 disables).
    OPSD_TASK_REWARD      v1: add the SearchGym F1 task reward on top of
                          pure distillation ("1"/"true").
    OPSD_JSD_BETA         v2 mixture weight (0 = forward KL, 1 = reverse KL;
                          default 0.0, the paper's main setting).
    OPSD_JSD_TOKEN_CLIP   v2 per-token JSD upper clip (default 0.05; 0 off).
    OPSD_LOSS_TEMPERATURE v2 softmax temperature for both distributions
                          (default 1.0).

The module keeps slime/torch imports lazy so the pure logic stays
unit-testable from the repo venv (tests/test_opsd.py).
"""

import os
import re

import numpy as np

from experiments.rewards import searchgym_f1_score

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

# Advantage estimators slime group-normalizes rewards for by default
_NORMALIZED_ESTIMATORS = ("grpo", "gspo", "cispo", "reinforce_plus_plus_baseline")
_STD_ESTIMATORS = ("grpo", "gspo", "cispo")

# ---------------------------------------------------------------------------
# env-var knobs (slime drops unknown CLI flags)
# ---------------------------------------------------------------------------


def _env_flag(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name, default):
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return float(value)


# ---------------------------------------------------------------------------
# privileged context (teacher prompt)
# ---------------------------------------------------------------------------

TRANSITION_PROMPT = (
    "After reading the verified solution above, make sure you truly understand the "
    "reasoning behind it — do not copy or paraphrase it. Now, using your own words and "
    "independent reasoning, find the same final answer to the question above. You may "
    "call the search engine and access pages. Reason step by step, and put your final "
    "answer inside <answer> and </answer>."
)


def build_privileged_user_content(question, answer, path_description=None):
    """The teacher's user message: question + verified solution (+ optional
    reasoning path) + transition prompt. Mirrors the official OPSD collator
    (OPSD-official/data_collator.py) restructured for the SearchGym action
    format."""
    solution = str(answer)
    if path_description:
        solution += f"\nVerified reasoning path: {path_description}"
    return (
        f"{question}\n\n"
        "Here is the verified solution to this question:\n"
        f"=== Verified Solution Begin ===\n{solution}\n=== Verified Solution End ===\n\n"
        f"{TRANSITION_PROMPT}"
    )


def build_privileged_prompt(question, answer, path_description=None, system_prompt=""):
    """Plain-text privileged prompt (system + user + assistant think prefix).
    In slime the chat template is applied by the generate function with the
    rollout tokenizer; this string builder keeps the logic testable."""
    user = build_privileged_user_content(question, answer, path_description)
    prefix = system_prompt + "\n\n" if system_prompt else ""
    return f"{prefix}User: {user}\n\nAssistant: <think>"


# ---------------------------------------------------------------------------
# task reward (SearchGym F1, shared with the plain searchgym preset)
# ---------------------------------------------------------------------------


def extract_last_answer(text):
    matches = _ANSWER_RE.findall(text or "")
    return matches[-1].strip() if matches else None


def compute_task_reward(sample):
    answer = extract_last_answer(sample.response)
    if answer is None:
        return 0.0
    targets = sample.label["ground_truth"]["target"]
    return max(searchgym_f1_score(answer, str(gt)) for gt in targets)


# ---------------------------------------------------------------------------
# v1: teacher server plumbing (sampled-token reverse KL)
# ---------------------------------------------------------------------------


def build_teacher_request(tokens):
    """``/generate`` payload: score the given token sequence without
    generating (``max_new_tokens=0``, full-sequence log-probs)."""
    return {
        "input_ids": list(tokens),
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 0,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
        "logprob_start_len": 0,
    }


async def fetch_teacher_response(args, tokens):
    """Send the trajectory token IDs to the self-teacher server
    (``args.rm_url``), which runs the model's initial checkpoint."""
    from slime.utils.http_utils import post  # slime env only

    response = await post(args.rm_url, build_teacher_request(tokens))
    if "meta_info" not in response or "input_token_logprobs" not in response["meta_info"]:
        raise RuntimeError(
            f"teacher response missing input_token_logprobs (rm_url={args.rm_url}); "
            "make sure the teacher server runs the same sglang version as the training env."
        )
    return response


async def reward_func(args, sample, **kwargs):
    """Task F1 (optional) + teacher log-prob response as a reward dict.

    Sends ``sample.teacher_tokens`` (privileged prompt + trajectory), so the
    teacher scores the student's tokens conditioned on the verified solution.
    """
    score = compute_task_reward(sample) if _env_flag("OPSD_TASK_REWARD") else 0.0
    tokens = getattr(sample, "teacher_tokens", None) or sample.tokens
    teacher_response = await fetch_teacher_response(args, tokens)
    return {"score": score, "teacher_response": teacher_response}


def parse_teacher_logprobs(teacher_response, response_length):
    """Teacher log-prob per response token, aligned with the student's
    response span.

    ``input_token_logprobs`` covers the whole input (privileged prompt +
    response); entry 0 is the first prompt token (no conditioning context),
    so it is dropped, and the last ``response_length`` entries correspond to
    the response tokens (sglang truncates long inputs from the left, so the
    response tail survives).
    """
    items = teacher_response["meta_info"]["input_token_logprobs"][1:]
    logprobs = [float(item[0]) for item in items]
    if len(logprobs) < response_length:
        raise RuntimeError(
            f"teacher logprobs too short: {len(logprobs)} < response_length {response_length}; "
            "the teacher's context length cut into the response — raise the teacher server's "
            "context length."
        )
    return logprobs[-response_length:]


def group_normalize(raw_rewards, n_samples_per_prompt, rollout_batch_size, std_normalization=True):
    """Replicate slime's default GRPO reward normalization (a custom
    post-process hook replaces it). Returns a list of floats.

    Full batches reshape to ``(rollout_batch_size, n_samples_per_prompt)``
    and normalize within each prompt group; partial batches (last rollout)
    fall back to a single group over all samples. Matches
    ``slime.ray.rollout._post_process_rewards`` semantics, including
    torch.std()'s unbiased (ddof=1) standard deviation.
    """
    rewards = np.asarray(raw_rewards, dtype=np.float64)
    if rewards.shape[-1] == n_samples_per_prompt * rollout_batch_size:
        rewards = rewards.reshape(-1, n_samples_per_prompt)
    else:
        rewards = rewards.reshape(1, -1)
    rewards = rewards - rewards.mean(axis=-1, keepdims=True)
    if std_normalization:
        std = rewards.std(axis=-1, keepdims=True, ddof=1)
        rewards = rewards / (std + 1e-6)
    return rewards.flatten().tolist()


def post_process_rewards(args, samples):
    """Split reward dicts into (raw task rewards, normalized task rewards)
    and attach teacher log-probs to each sample for the OPD KL penalty.

    Runs in the slime env (torch import is lazy on purpose).
    """
    import torch

    raw_rewards = []
    for sample in samples:
        reward = sample.reward
        if isinstance(reward, dict) and "teacher_response" in reward:
            raw_rewards.append(float(reward["score"]))
            teacher_log_probs = torch.tensor(
                parse_teacher_logprobs(reward["teacher_response"], sample.response_length),
                dtype=torch.float32,
            )
        else:
            # reward missing (rm failed / aborted rollout): keep the scalar
            # task score and zero the teacher term so the advantage vector
            # stays well-shaped.
            raw_rewards.append(float(reward) if reward is not None else 0.0)
            teacher_log_probs = torch.zeros(sample.response_length, dtype=torch.float32)
        sample.teacher_log_probs = teacher_log_probs

    if args.rewards_normalization and args.advantage_estimator in _NORMALIZED_ESTIMATORS:
        rewards = group_normalize(
            raw_rewards,
            args.n_samples_per_prompt,
            args.rollout_batch_size,
            std_normalization=args.grpo_std_normalization
            and args.advantage_estimator in _STD_ESTIMATORS,
        )
    else:
        rewards = raw_rewards
    return raw_rewards, rewards


def clipped_grpo_opd_advantage(args, rollout_data):
    """Custom advantage function: GRPO returns + clipped reverse-KL penalty.

    Replicates the built-in GRPO branch (``get_grpo_returns``) and
    ``apply_opd_kl_to_advantages`` (slime/backends/megatron_utils/loss.py),
    with one difference: the per-token reverse-KL term
    ``d̂_t = logp_s(t) − logp_t(t)`` is symmetrically clipped to
    ``±OPSD_TINKER_CLIP`` (our stabilization extension; the paper's tinker
    variant ships no clipping). ``--use-opd`` must NOT be set with this
    function, or the penalty would be applied twice.

    Must set ``rollout_data["advantages"]`` and ``rollout_data["returns"]``.
    """
    import torch

    kl = rollout_data["kl"]
    rewards = torch.tensor(rollout_data["rewards"], dtype=torch.float32, device=kl[0].device)
    # GRPO returns (ppo_utils.get_grpo_returns): constant per-sample tensors
    returns = [torch.ones_like(kl[i]) * rewards[i] for i in range(len(rewards))]
    advantages = [r for r in returns]

    # Student log-probs: prefer the rollout-time sampling log-probs (the
    # honest on-policy distribution the tokens were drawn from — exactly the
    # Monte Carlo term of the reverse KL). Without --use-opd slime skips the
    # log_probs pre-pass (actor.py can_reuse_log_probs_in_loss), so
    # rollout_data["log_probs"] may be absent; fall back to it when present.
    # Observation positions carry 0.0 placeholders, but those are masked out
    # by loss_masks in the policy loss and in whitening.
    student_log_probs = (
        rollout_data.get("log_probs") or rollout_data.get("rollout_log_probs")
    )
    teacher_log_probs = rollout_data.get("teacher_log_probs")
    if not teacher_log_probs:
        raise ValueError("OPSD v1 requires sample.teacher_log_probs (run the opsd reward path).")

    clip = _env_float("OPSD_TINKER_CLIP", 0.05)
    reverse_kls = []
    for i, adv in enumerate(advantages):
        reverse_kl = student_log_probs[i] - teacher_log_probs[i]
        if clip > 0:
            reverse_kl = reverse_kl.clamp(-clip, clip)
        advantages[i] = adv - args.opd_kl_coef * reverse_kl
        reverse_kls.append(reverse_kl)

    # same log key as slime's built-in apply_opd_kl_to_advantages
    rollout_data["opd_reverse_kl"] = reverse_kls
    rollout_data["advantages"] = advantages
    rollout_data["returns"] = returns


# ---------------------------------------------------------------------------
# v2: full-vocabulary generalized JSD (custom loss)
# ---------------------------------------------------------------------------


def _log_softmax_np(x):
    z = x - x.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def _kl_div_np(input_logp, target_logp):
    """PyTorch ``F.kl_div(input, target, reduction="none", log_target=True)``
    semantics: pointwise ``exp(target) * (target - input)``, i.e.
    KL(target ‖ input)."""
    return (np.exp(target_logp) * (target_logp - input_logp)).sum(-1)


def generalized_jsd_np(student_logits, teacher_logits, beta=0.0, temperature=1.0,
                       top_k=None, token_clip=None):
    """Numpy reference of the official generalized JSD
    (OPSD-official/opsd_trainer.py:382, Eq. (1) of arXiv:2306.13649).

    ``beta=0`` → forward KL, ``beta=1`` → reverse KL, else the β-mixture JSD
    ``β·KL(M‖P_T) + (1−β)·KL(M‖P_S)`` with ``M = β·P_T + (1−β)·P_S``.
    Returns per-token divergences with shape ``student_logits.shape[:-1]``.
    """
    if temperature != 1.0:
        student_logits = student_logits / temperature
        teacher_logits = teacher_logits / temperature
    if top_k:
        keep = np.argsort(-teacher_logits, axis=-1)[:, :top_k]
        student_logits = np.take_along_axis(student_logits, keep, axis=-1)
        teacher_logits = np.take_along_axis(teacher_logits, keep, axis=-1)

    s_logp = _log_softmax_np(student_logits)
    t_logp = _log_softmax_np(teacher_logits)

    if beta == 0:
        jsd = _kl_div_np(s_logp, t_logp)
    elif beta == 1:
        jsd = _kl_div_np(t_logp, s_logp)
    else:
        m_logp = np.logaddexp(s_logp + np.log1p(-beta), t_logp + np.log(beta))
        jsd = beta * _kl_div_np(m_logp, t_logp) + (1 - beta) * _kl_div_np(m_logp, s_logp)

    if token_clip is not None:
        jsd = np.minimum(jsd, token_clip)
    return jsd


def _log_softmax_torch(x):
    import torch.nn.functional as F

    return F.log_softmax(x, dim=-1)


def generalized_jsd_torch(student_logits, teacher_logits, beta=0.0, temperature=1.0,
                          top_k=None, token_clip=None):
    """Torch port of the official generalized JSD — same semantics as
    ``generalized_jsd_np`` (gradients flow through ``student_logits`` only
    if the caller detaches ``teacher_logits``). Returns per-token
    divergences with shape ``student_logits.shape[:-1]``."""
    import torch
    import torch.nn.functional as F

    if temperature != 1.0:
        student_logits = student_logits / temperature
        teacher_logits = teacher_logits / temperature
    if top_k:
        _, indices = torch.topk(teacher_logits, k=top_k, dim=-1)
        student_logits = torch.gather(student_logits, dim=-1, index=indices)
        teacher_logits = torch.gather(teacher_logits, dim=-1, index=indices)

    s_logp = F.log_softmax(student_logits, dim=-1)
    t_logp = F.log_softmax(teacher_logits, dim=-1)

    if beta == 0:
        jsd = F.kl_div(s_logp, t_logp, reduction="none", log_target=True).sum(-1)
    elif beta == 1:
        jsd = F.kl_div(t_logp, s_logp, reduction="none", log_target=True).sum(-1)
    else:
        beta_t = torch.tensor(beta, dtype=s_logp.dtype, device=s_logp.device)
        m_logp = torch.logsumexp(
            torch.stack([s_logp + torch.log1p(-beta_t), t_logp + torch.log(beta_t)]), dim=0
        )
        kl_t = F.kl_div(m_logp, t_logp, reduction="none", log_target=True).sum(-1)
        kl_s = F.kl_div(m_logp, s_logp, reduction="none", log_target=True).sum(-1)
        jsd = beta * kl_t + (1 - beta) * kl_s

    if token_clip is not None:
        jsd = jsd.clamp(max=token_clip)
    return jsd


def convert_samples_to_train_data(args, samples):
    """Custom train-data conversion (v2): expands each rollout sample into
    TWO interleaved batch entries — student view (question prompt) and
    teacher view (privileged prompt) sharing one rollout id — using only
    standard keys so the entries ride through slime's data pipeline.

    Mirrors the default ``_convert_samples_to_train_data``
    (slime/ray/rollout.py:749-866) semantics; extra requirements:
    every sample carries ``teacher_tokens`` (set by the generate function).
    """
    if samples and isinstance(samples[0], list):
        samples = [s for group in samples for s in group]

    raw_rewards = [sample.get_reward_value(args) for sample in samples]
    if args.rewards_normalization and args.advantage_estimator in _NORMALIZED_ESTIMATORS:
        rewards = group_normalize(
            raw_rewards,
            args.n_samples_per_prompt,
            args.rollout_batch_size,
            std_normalization=args.grpo_std_normalization
            and args.advantage_estimator in _STD_ESTIMATORS,
        )
    else:
        rewards = raw_rewards

    # rollout ids: mirror the default tmp-id assignment
    rollout_ids = [sample.rollout_id for sample in samples]
    existed = set(rid for rid in rollout_ids if rid is not None)
    tmp_id = 0
    for i, rid in enumerate(rollout_ids):
        if rid is None:
            while tmp_id in existed:
                tmp_id += 1
            rollout_ids[i] = tmp_id
            existed.add(tmp_id)

    n = len(samples)
    entries = {
        "tokens": [],
        "response_lengths": [],
        "rewards": [],
        "raw_reward": [],
        "truncated": [],
        "sample_indices": [],
        "rollout_ids": [],
        "loss_masks": [],
    }
    mask_sums = []
    for i, sample in enumerate(samples):
        if getattr(sample, "teacher_tokens", None) is None:
            raise RuntimeError(
                "OPSD v2 requires sample.teacher_tokens (privileged prompt + response); "
                "the generate function must set it."
            )
        if sample.loss_mask is None:
            sample.loss_mask = [1] * sample.response_length
        assert len(sample.loss_mask) == sample.response_length, (
            f"loss mask length {len(sample.loss_mask)} != response length {sample.response_length}"
        )
        if getattr(sample, "remove_sample", False):
            sample.loss_mask = [0] * sample.response_length
        truncated = 1 if getattr(sample.status, "name", None) == "TRUNCATED" else 0
        rid = rollout_ids[i]
        mask_sum = sum(sample.loss_mask)
        mask_sums.append(mask_sum)

        # student entry (even position)
        entries["tokens"].append(sample.tokens)
        entries["response_lengths"].append(sample.response_length)
        entries["rewards"].append(rewards[i])
        entries["raw_reward"].append(raw_rewards[i])
        entries["truncated"].append(truncated)
        entries["sample_indices"].append(sample.index)
        entries["rollout_ids"].append(rid)
        entries["loss_masks"].append(sample.loss_mask)

        # teacher entry (odd position): privileged prompt + the same
        # response tokens; the response loss mask stays identical.
        entries["tokens"].append(sample.teacher_tokens)
        entries["response_lengths"].append(sample.response_length)
        entries["rewards"].append(0.0)
        entries["raw_reward"].append(0.0)
        entries["truncated"].append(truncated)
        entries["sample_indices"].append(sample.index + 10**9)
        entries["rollout_ids"].append(rid)
        entries["loss_masks"].append(sample.loss_mask)

    # per-rollout mask sums broadcast to both views (student total only, so
    # the reducer sees one rollout's true token count). mask_sums has one
    # entry per rollout; entries are interleaved pairs, so accumulate on
    # student (even) positions only.
    rollout_total = {}
    for i, rid in enumerate(entries["rollout_ids"]):
        if i % 2 == 0:
            rollout_total[rid] = rollout_total.get(rid, 0) + mask_sums[i // 2]
    entries["rollout_mask_sums"] = [rollout_total[rid] for rid in entries["rollout_ids"]]

    if samples[0].rollout_log_probs is not None:
        entries["rollout_log_probs"] = [
            logps for sample in samples for logps in (sample.rollout_log_probs, sample.rollout_log_probs)
        ]

    return entries


def opsd_custom_loss(args, batch, logits, sum_of_sample_mean):
    """Custom loss (v2): full-vocabulary generalized JSD between student and
    teacher views of the same rollout, packed pairwise into one micro-batch.

    - entries must be interleaved [s_0, t_0, s_1, t_1, ...] (even index =
      student, odd = teacher) — guaranteed by ``convert_samples_to_train_data``
      plus a fixed even ``--micro-batch-size``;
    - response logits are sliced per entry with slime's own ``get_responses``
      (loss.py:97), which handles the packed-sequence offsets;
    - the teacher side is detached: gradients flow only through the student
      logits;
    - masking: the student's response loss mask (observation blocks from the
      search loop stay excluded);
    - returns the SUM of per-student-entry masked means (slime's scaling
      contract: the outer rescale divides by the rollout count).

    Requires CP=1 (positional pairing) and DP=1.
    """
    import torch
    from slime.backends.megatron_utils.loss import get_responses

    unconcat_tokens = batch["unconcat_tokens"]
    n_entries = len(unconcat_tokens)
    if n_entries % 2 != 0:
        raise ValueError(f"opsd_custom_loss expects interleaved student/teacher pairs; got {n_entries} entries")

    chunks = list(
        get_responses(
            logits,
            args=args,
            unconcat_tokens=unconcat_tokens,
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
            apply_temperature=False,
        )
    )
    assert len(chunks) == n_entries

    beta = _env_float("OPSD_JSD_BETA", 0.0)
    token_clip = _env_float("OPSD_JSD_TOKEN_CLIP", 0.05) or None
    temperature = _env_float("OPSD_LOSS_TEMPERATURE", 1.0)

    loss_masks = batch["loss_masks"]
    total_loss = None
    jsd_sum = mask_total = 0.0
    for i in range(0, n_entries, 2):
        student_logits, _ = chunks[i]
        teacher_logits, _ = chunks[i + 1]
        mask = loss_masks[i].to(student_logits.dtype)
        if student_logits.shape[0] != teacher_logits.shape[0]:
            raise ValueError(
                f"student/teacher response mismatch at pair {i // 2}: "
                f"{student_logits.shape[0]} vs {teacher_logits.shape[0]}"
            )

        jsd = generalized_jsd_torch(
            student_logits, teacher_logits.detach(),
            beta=beta, temperature=temperature, token_clip=token_clip,
        )
        mask_sum = mask.sum().clamp_min(1.0)
        masked_mean = (jsd * mask).sum() / mask_sum
        # Count BOTH entries of the pair (identical JSD value, only the
        # student side carries gradients): the outer rescale divides by the
        # entry count, mirroring the built-in losses' sum-over-samples
        # convention.
        total_loss = 2.0 * masked_mean if total_loss is None else total_loss + 2.0 * masked_mean

        jsd_sum += float((jsd * mask).sum())
        mask_total += float(mask_sum)

    if total_loss is None:
        total_loss = logits.sum() * 0.0  # keep autograd alive on empty mb

    log = {
        "opsd_jsd": jsd_sum / max(mask_total, 1.0),
        "opsd_jsd_beta": beta,
        "opsd_jsd_clip": 0.0 if token_clip is None else token_clip,
    }
    return total_loss, log
