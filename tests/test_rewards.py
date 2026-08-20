from search_harness.graph.trace import StepRecord, Trajectory
from search_harness.rl import RewardSum

from experiments.eval import em_match
from experiments.rewards import (
    EMOutcomeReward,
    F1OutcomeReward,
    FormatOutcomeReward,
    SearchR1FormatReward,
    compute_score_em,
    extract_solution,
    is_valid_sequence,
    searchgym_f1_score,
)


def _trajectory(final_payload, steps=0):
    return Trajectory(
        steps=[StepRecord(node="policy", payload={}, latency_ms=1.0)] * steps,
        final_payload=final_payload,
        terminated=True,
    )


def test_em_outcome_reward():
    reward = EMOutcomeReward()
    assert reward.outcome_reward(_trajectory({"answer": "Paris", "gold": ["paris"]})) == 1.0
    assert reward.outcome_reward(_trajectory({"answer": "Paris", "gold": "Paris, France"})) == 0.0
    # slime label shape
    assert reward.outcome_reward(_trajectory({"answer": "Paris", "gold": {"target": ["Paris"]}})) == 1.0
    # missing gold / missing answer
    assert reward.outcome_reward(_trajectory({"answer": "Paris"})) == 0.0
    assert reward.outcome_reward(_trajectory({"gold": ["Paris"]})) == 0.0


def test_f1_outcome_reward():
    reward = F1OutcomeReward()
    assert reward.outcome_reward(_trajectory({"answer": "Paris, France", "gold": ["Paris"]})) > 0.5
    assert reward.outcome_reward(_trajectory({"answer": "totally", "gold": ["different"]})) == 0.0


def test_format_outcome_reward():
    reward = FormatOutcomeReward(score=0.2)
    assert reward.outcome_reward(_trajectory({"answer": "Paris"})) == 0.2
    assert reward.outcome_reward(_trajectory({"answer": ""})) == 0.0


def test_reward_sum():
    trajectory = _trajectory({"answer": "Paris", "gold": ["Paris"]})
    reward = RewardSum([(EMOutcomeReward(), 1.0), (FormatOutcomeReward(score=0.2), 1.0)])
    assert reward.outcome_reward(trajectory) == 1.2


def test_process_rewards_default_sparse():
    reward = EMOutcomeReward()
    trajectory = _trajectory({"answer": "Paris", "gold": ["Paris"]}, steps=3)
    assert reward.process_rewards(trajectory) == [0.0, 0.0, 1.0]
    assert reward.process_rewards(_trajectory({})) == []


def test_extract_solution():
    assert extract_solution("<answer> Paris </answer>") == "Paris"
    assert extract_solution("no answer here") is None
    # last answer wins when repeated
    assert extract_solution("<answer>A</answer> x <answer>B</answer>") == "B"


def test_is_valid_sequence():
    valid = "<think>need facts</think><search>who is x</search><information>d</information><think>ok</think><answer>Paris</answer>"
    assert is_valid_sequence(valid, require_assistant_marker=False)[0] is True
    assert is_valid_sequence("<answer>Paris</answer>", require_assistant_marker=False)[0] is False
    assert is_valid_sequence("<think>x</think><search>q</search>", require_assistant_marker=False)[0] is False
    # assistant marker required by default (slime scoring input)
    assert is_valid_sequence(valid)[0] is False
    assert is_valid_sequence("<|im_start|>assistant\n" + valid)[0] is True


def test_compute_score_em():
    valid = "<think>t</think><search>q</search><information>d</information><think>t</think><answer>Paris</answer>"
    gt = {"target": ["Paris"]}
    assert compute_score_em("<|im_start|>assistant\n" + valid, gt) == 1.0
    # correct answer but invalid format
    assert compute_score_em("<answer>Paris</answer>", gt) == 0.8
    # valid format, empty answer
    assert compute_score_em("<|im_start|>assistant\n<think>t</think><answer></answer>", gt) == 0.2
    # invalid, no answer
    assert compute_score_em("garbage", gt) == 0.0
    # wrong answer, invalid format
    assert compute_score_em("<answer>London</answer>", gt) == 0.1
    # format_score alias maps to structure_format_score
    assert compute_score_em("<|im_start|>assistant\n" + valid, gt, format_score=0.5) == 1.0
    # retrieval bonus: gold appears inside <information>
    retrieval = "<think>t</think><search>q</search><information>capital of France is Paris</information><think>t</think><answer>?</answer>"
    assert abs(compute_score_em("<|im_start|>assistant\n" + retrieval, gt) - 0.3) < 1e-9


def test_search_r1_format_reward():
    reward = SearchR1FormatReward(score=0.2)
    valid_msg = {"role": "assistant", "content": "<think>t</think><search>q</search><information>d</information><think>t</think><answer>Paris</answer>"}
    assert reward.outcome_reward(_trajectory({"messages": [valid_msg]})) == 0.2
    invalid_msg = {"role": "assistant", "content": "no tags here"}
    assert reward.outcome_reward(_trajectory({"messages": [invalid_msg]})) == 0.0
    assert reward.outcome_reward(_trajectory({})) == 0.0


def test_searchgym_f1_score():
    assert searchgym_f1_score("May 16, 2005", "May 16, 2005") == 1.0
    # set-based token F1: subset answers score proportionally
    assert searchgym_f1_score("mRNA", "messenger RNA (mRNA)") > 0.0
    assert searchgym_f1_score("totally different", "mRNA") == 0.0
    # bool mapping (True/False -> yes/no)
    assert searchgym_f1_score("True", "yes") == 1.0
    assert searchgym_f1_score("yes", "True") == 1.0
    # numeric answers: punctuation becomes a token split (set-based F1),
    # so identical formatting scores 1.0, differently formatted numbers 0.0
    assert searchgym_f1_score("43,271", "43,271") == 1.0
    assert searchgym_f1_score("43,271", "43271") == 0.0
    # chinese character-set parsing: subset answers get partial credit
    assert abs(searchgym_f1_score("北京", "北京市") - 0.8) < 1e-9


def test_em_reward_matches_eval_semantics():
    # cross-check the wiring: trajectory reward == string scorer
    trajectory = _trajectory({"answer": "The Cat", "gold": ["a cat"]})
    assert EMOutcomeReward().outcome_reward(trajectory) == em_match("The Cat", "a cat")
