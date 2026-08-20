"""Tests for experiments/opsd.py — pure logic only.

Runs in the repo venv (numpy available; slime/torch are NOT — the module
keeps those imports lazy). The slime-env-only hooks (teacher HTTP call,
custom advantage function, custom loss) are covered by the smoke runs.
"""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import opsd


# ---------------------------------------------------------------------------
# privileged prompt construction
# ---------------------------------------------------------------------------


def test_build_privileged_user_content():
    user = opsd.build_privileged_user_content(
        "Where is X?", "Lyra", path_description="X -> city -> Lyra"
    )
    assert "Where is X?" in user
    assert "Lyra" in user
    assert "X -> city -> Lyra" in user
    assert "Verified Solution Begin" in user
    assert opsd.TRANSITION_PROMPT in user


def test_build_privileged_prompt_structure():
    prompt = opsd.build_privileged_prompt("Q?", "A", system_prompt="SYS")
    assert prompt.startswith("SYS\n\nUser: Q?")
    assert "Assistant: <think>" in prompt
    # without system prompt, no dangling separator
    prompt2 = opsd.build_privileged_prompt("Q?", "A")
    assert prompt2.startswith("User: Q?")


# ---------------------------------------------------------------------------
# task reward
# ---------------------------------------------------------------------------


class FakeStatus:
    def __init__(self, name):
        self.name = name


class FakeSample:
    def __init__(self, response="", label=None, tokens=None, teacher_tokens=None,
                 response_length=0, loss_mask=None, rollout_id=None, index=0,
                 status="COMPLETED", rollout_log_probs=None, reward=0.0):
        self.response = response
        self.label = label
        self.tokens = tokens or []
        self.teacher_tokens = teacher_tokens
        self.response_length = response_length
        self.loss_mask = loss_mask
        self.rollout_id = rollout_id
        self.index = index
        self.status = FakeStatus(status)
        self.rollout_log_probs = rollout_log_probs
        self.reward = reward
        self.remove_sample = False

    def get_reward_value(self, args):
        return self.reward


def test_extract_last_answer():
    assert opsd.extract_last_answer("think <answer> Alice </answer> end") == "Alice"
    # last block wins
    assert (
        opsd.extract_last_answer("<answer> a </answer> x <answer> b </answer>") == "b"
    )
    assert opsd.extract_last_answer("no answer here") is None
    assert opsd.extract_last_answer(None) is None


def test_compute_task_reward():
    label = {"ground_truth": {"target": ["Alice"]}}
    sample = FakeSample(response="<answer> Alice </answer>", label=label)
    assert opsd.compute_task_reward(sample) == 1.0

    # max over targets
    label2 = {"ground_truth": {"target": ["Bob", "Alice"]}}
    sample2 = FakeSample(response="<answer> Alice </answer>", label=label2)
    assert opsd.compute_task_reward(sample2) == 1.0

    # no answer block -> 0.0
    sample3 = FakeSample(response="<think> ... </think>", label=label)
    assert opsd.compute_task_reward(sample3) == 0.0


# ---------------------------------------------------------------------------
# v1: teacher logprob parsing
# ---------------------------------------------------------------------------


def test_build_teacher_request():
    payload = opsd.build_teacher_request([1, 2, 3])
    assert payload["input_ids"] == [1, 2, 3]
    assert payload["sampling_params"]["max_new_tokens"] == 0
    assert payload["return_logprob"] is True


def _teacher_response(n, logp_start=-1.0):
    return {
        "meta_info": {
            "input_token_logprobs": [[logp_start - i, i] for i in range(n)]
        }
    }


def test_parse_teacher_logprobs():
    # _teacher_response(n) = [[-1-i, i]] -> entries [1:] are [-2 .. -n],
    # the last `response_length` of them correspond to the response tokens.
    logps = opsd.parse_teacher_logprobs(_teacher_response(10), response_length=4)
    assert logps == [-7.0, -8.0, -9.0, -10.0]

    # full-span response
    logps = opsd.parse_teacher_logprobs(_teacher_response(5), response_length=4)
    assert logps == [-2.0, -3.0, -4.0, -5.0]


def test_parse_teacher_logprobs_too_short():
    with pytest.raises(RuntimeError):
        opsd.parse_teacher_logprobs(_teacher_response(5), response_length=6)


# ---------------------------------------------------------------------------
# reward group normalization (slime default semantics)
# ---------------------------------------------------------------------------


def test_group_normalize_full_batch():
    # two groups of 4; group 1 raw [0,2,4,6] (mean 3), group 2 [1,3,5,7] (mean 4)
    # centered: [-3,-1,1,3] both; std ddof=1 = sqrt(20/3) ≈ 2.58199
    raw = [0.0, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0]
    out = opsd.group_normalize(raw, n_samples_per_prompt=4, rollout_batch_size=2)
    std = np.sqrt(20 / 3)
    expected = [-3 / std, -1 / std, 1 / std, 3 / std] * 2
    assert out == pytest.approx(expected, abs=1e-5)


def test_group_normalize_partial_batch():
    # 6 samples with n=4, batch=2 -> 6 != 8, single group over all
    raw = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    out = opsd.group_normalize(raw, n_samples_per_prompt=4, rollout_batch_size=2)
    centered = [-5.0, -3.0, -1.0, 1.0, 3.0, 5.0]
    std = np.sqrt(14.0)  # ddof=1
    expected = [c / std for c in centered]
    assert out == pytest.approx(expected, abs=1e-5)


def test_group_normalize_no_std():
    raw = [0.0, 2.0, 4.0, 6.0]
    out = opsd.group_normalize(raw, n_samples_per_prompt=4, rollout_batch_size=1,
                               std_normalization=False)
    assert out == pytest.approx([-3.0, -1.0, 1.0, 3.0], abs=1e-6)


# ---------------------------------------------------------------------------
# generalized JSD (numpy reference vs probability-space definition)
# ---------------------------------------------------------------------------


def _softmax(x):
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _kl_prob(p, q):
    """KL(p ‖ q) in probability space (p, q row vectors)."""
    return (p * np.log(p / q)).sum(-1)


def test_jsd_beta0_forward_kl():
    s_logits = np.array([[0.0, 0.0, 0.0]])  # uniform
    t_logits = np.array([[5.0, 0.0, 0.0]])  # near one-hot
    jsd = opsd.generalized_jsd_np(s_logits, t_logits, beta=0.0)
    p_s, p_t = _softmax(s_logits), _softmax(t_logits)
    expected = _kl_prob(p_t, p_s)  # official convention: F.kl_div(s, t) = KL(t ‖ s)
    assert jsd[0] == pytest.approx(expected[0], abs=1e-5)
    assert expected[0] > 1.0  # sanity: KL(one-hot ‖ uniform) ≈ log 3


def test_jsd_beta1_reverse_kl():
    s_logits = np.array([[0.0, 0.0, 0.0]])
    t_logits = np.array([[5.0, 0.0, 0.0]])
    jsd = opsd.generalized_jsd_np(s_logits, t_logits, beta=1.0)
    p_s, p_t = _softmax(s_logits), _softmax(t_logits)
    expected = _kl_prob(p_s, p_t)
    assert jsd[0] == pytest.approx(expected[0], abs=1e-5)


def test_jsd_mixture_beta_half():
    s_logits = np.array([[1.0, 0.5, 0.0]])
    t_logits = np.array([[0.0, 2.0, 1.0]])
    beta = 0.5
    jsd = opsd.generalized_jsd_np(s_logits, t_logits, beta=beta)
    p_s, p_t = _softmax(s_logits), _softmax(t_logits)
    m = beta * p_t + (1 - beta) * p_s
    # official code convention: F.kl_div(input, target) = KL(target ‖ input),
    # so kl_teacher = KL(P_T‖M), kl_student = KL(P_S‖M) — swapped vs the
    # paper's equation (see OPSD-official/opsd_trainer.py:454-460).
    expected = beta * _kl_prob(p_t, m) + (1 - beta) * _kl_prob(p_s, m)
    assert jsd[0] == pytest.approx(expected[0], abs=1e-5)


def test_jsd_token_clip():
    s_logits = np.array([[0.0, 0.0, 0.0]])
    t_logits = np.array([[5.0, 0.0, 0.0]])
    raw = opsd.generalized_jsd_np(s_logits, t_logits, beta=0.0)
    clipped = opsd.generalized_jsd_np(s_logits, t_logits, beta=0.0, token_clip=0.05)
    assert raw[0] > 0.05
    assert clipped[0] == pytest.approx(0.05)


def test_jsd_identical_distributions():
    x = np.array([[1.0, 2.0, 3.0]])
    for beta in (0.0, 0.5, 1.0):
        jsd = opsd.generalized_jsd_np(x, x, beta=beta)
        assert jsd[0] == pytest.approx(0.0, abs=1e-5)


def test_jsd_temperature():
    s_logits = np.array([[0.0, 0.0, 0.0]])
    t_logits = np.array([[5.0, 0.0, 0.0]])
    jsd_t1 = opsd.generalized_jsd_np(s_logits, t_logits, beta=0.0, temperature=1.0)
    jsd_t2 = opsd.generalized_jsd_np(s_logits, t_logits, beta=0.0, temperature=2.0)
    assert jsd_t2[0] < jsd_t1[0]  # higher temperature flattens distributions


def test_jsd_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    from experiments.opsd import generalized_jsd_torch

    rng = np.random.RandomState(0)
    s = rng.randn(3, 7).astype(np.float32)
    t = rng.randn(3, 7).astype(np.float32)
    for beta in (0.0, 0.5, 1.0):
        np_jsd = opsd.generalized_jsd_np(s, t, beta=beta, token_clip=0.2)
        th_jsd = generalized_jsd_torch(
            torch.tensor(s), torch.tensor(t), beta=beta, token_clip=0.2
        ).numpy()
        assert th_jsd == pytest.approx(np_jsd, abs=1e-5)


# ---------------------------------------------------------------------------
# v2: train-data conversion (2N interleaved entries)
# ---------------------------------------------------------------------------


def _fake_args():
    return SimpleNamespace(
        rewards_normalization=False,
        advantage_estimator="grpo",
        grpo_std_normalization=True,
        n_samples_per_prompt=4,
        rollout_batch_size=1,
        rollout_top_p=1.0,
    )


def _make_sample(i, response_len=3):
    return FakeSample(
        response="<answer> x </answer>",
        label={"ground_truth": {"target": ["x"]}},
        tokens=[101, 201 + i, 301],
        teacher_tokens=[401, 501 + i, 601],
        response_length=response_len,
        loss_mask=[1, 1, 0],
        rollout_id=None,
        index=i,
        status="COMPLETED",
        rollout_log_probs=[-0.1, -0.2, -0.3],
        reward=float(i),
    )


def test_convert_interleaved_pairs():
    args = _fake_args()
    samples = [_make_sample(0), _make_sample(1), _make_sample(2)]
    data = opsd.convert_samples_to_train_data(args, samples)

    assert len(data["tokens"]) == 6
    # interleaving: student/teacher/student/teacher...
    assert data["tokens"][0] == [101, 201, 301]
    assert data["tokens"][1] == [401, 501, 601]
    assert data["tokens"][2] == [101, 202, 301]
    assert data["tokens"][3] == [401, 502, 601]
    # teacher entries: zero rewards, same rollout id, synthetic index
    assert data["rewards"][0] == 0.0 and data["rewards"][2] == 1.0
    assert data["rewards"][1] == 0.0 and data["rewards"][3] == 0.0
    assert data["sample_indices"][1] == 0 + 10**9
    assert data["rollout_ids"][0] == data["rollout_ids"][1]
    assert data["rollout_ids"][2] == data["rollout_ids"][3]
    # response fields shared across the pair
    assert data["response_lengths"][0] == data["response_lengths"][1] == 3
    assert data["loss_masks"][0] == data["loss_masks"][1] == [1, 1, 0]
    assert data["truncated"] == [0] * 6
    # rollout_log_probs duplicated per view
    assert data["rollout_log_probs"][0] == data["rollout_log_probs"][1] == [-0.1, -0.2, -0.3]
    # rollout_mask_sums: student mask total broadcast to both views of a pair
    assert data["rollout_mask_sums"] == [2, 2, 2, 2, 2, 2]


def test_convert_missing_teacher_tokens_raises():
    args = _fake_args()
    sample = _make_sample(0)
    sample.teacher_tokens = None
    with pytest.raises(RuntimeError, match="teacher_tokens"):
        opsd.convert_samples_to_train_data(args, [sample])


def test_convert_flattens_groups():
    args = _fake_args()
    data = opsd.convert_samples_to_train_data(args, [[_make_sample(0)], [_make_sample(1)]])
    assert len(data["tokens"]) == 4


def test_convert_normalized_rewards():
    args = SimpleNamespace(
        rewards_normalization=True,
        advantage_estimator="grpo",
        grpo_std_normalization=True,
        n_samples_per_prompt=2,
        rollout_batch_size=2,
        rollout_top_p=1.0,
    )
    samples = [_make_sample(i) for i in range(4)]
    data = opsd.convert_samples_to_train_data(args, samples)
    student_rewards = data["rewards"][0::2]
    expected = opsd.group_normalize([0.0, 1.0, 2.0, 3.0], 2, 2)
    assert student_rewards == pytest.approx(expected, abs=1e-6)


# ---------------------------------------------------------------------------
# v1: reward_func contract (teacher fetch monkeypatched)
# ---------------------------------------------------------------------------


class FakeRmArgs:
    rm_url = "http://127.0.0.1:13141/generate"


def test_reward_func_returns_score_and_teacher_response(monkeypatch):
    captured = {}

    async def fake_fetch(args, tokens):
        captured["tokens"] = tokens
        return _teacher_response(5)

    monkeypatch.setattr(opsd, "fetch_teacher_response", fake_fetch)
    monkeypatch.delenv("OPSD_TASK_REWARD", raising=False)

    sample = FakeSample(
        response="<answer> Alice </answer>",
        label={"ground_truth": {"target": ["Alice"]}},
        tokens=[1, 2, 3],
        teacher_tokens=[9, 8, 7],
    )
    result = asyncio.run(opsd.reward_func(FakeRmArgs(), sample))
    # pure distillation by default: score 0 even though F1 would be 1.0
    assert result["score"] == 0.0
    assert "teacher_response" in result
    # privileged view is sent, not the plain tokens
    assert captured["tokens"] == [9, 8, 7]


def test_reward_func_task_reward_flag(monkeypatch):
    async def fake_fetch(args, tokens):
        return _teacher_response(5)

    monkeypatch.setattr(opsd, "fetch_teacher_response", fake_fetch)
    monkeypatch.setenv("OPSD_TASK_REWARD", "1")

    sample = FakeSample(
        response="<answer> Alice </answer>",
        label={"ground_truth": {"target": ["Alice"]}},
        tokens=[1, 2, 3],
    )
    result = asyncio.run(opsd.reward_func(FakeRmArgs(), sample))
    assert result["score"] == 1.0


def test_reward_func_falls_back_to_plain_tokens(monkeypatch):
    captured = {}

    async def fake_fetch(args, tokens):
        captured["tokens"] = tokens
        return _teacher_response(5)

    monkeypatch.setattr(opsd, "fetch_teacher_response", fake_fetch)
    monkeypatch.delenv("OPSD_TASK_REWARD", raising=False)

    sample = FakeSample(response="no answer", label={}, tokens=[1, 2, 3])
    asyncio.run(opsd.reward_func(FakeRmArgs(), sample))
    assert captured["tokens"] == [1, 2, 3]
