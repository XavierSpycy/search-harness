"""Concrete reward functions bridging rollout trajectories and eval scorers.

The string-level scorers live in :mod:`experiments.eval`; this module adds
the trajectory-aware layer on top of ``search_harness.rl.RewardFunction``
and ports the Search-R1 tag/format machinery (adapted from THUDM/slime's
``examples/search-r1/qa_em_format.py``) so the exact same scoring code
serves the harness-native rollout path and the slime training path
(``experiments/slime_generate.py``).

Two layers:
- trajectory-level: ``EMOutcomeReward`` / ``F1OutcomeReward`` /
  ``FormatOutcomeReward`` / ``SearchR1FormatReward`` — consume
  ``Trajectory`` (gold answers are expected in the payload under
  ``gold_key``, prediction under ``answer_key``).
- string-level: ``is_valid_sequence`` / ``extract_solution`` /
  ``compute_score_em`` — the Search-R1 EM + format shaping, usable
  directly from a slime custom reward function.
"""

import re
import string
from typing import Any, Dict, List, Optional, Sequence

from search_harness.graph.trace import Trajectory
from search_harness.rl import RewardFunction

from experiments.eval import em_match, f1_score, normalize_answer

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _targets(ground_truth: Any) -> List[str]:
    """Normalize gold answers to a list of strings.

    Accepts a list/tuple/single string, or the slime label shape
    ``{"target": [...]}``.
    """
    if isinstance(ground_truth, dict):
        ground_truth = ground_truth.get("target", [])
    if isinstance(ground_truth, str):
        return [ground_truth]
    if isinstance(ground_truth, Sequence):
        return [str(g) for g in ground_truth]
    return [str(ground_truth)]


def _payload_get(payload: Optional[Dict[str, Any]], key: str, default: Any) -> Any:
    return payload.get(key, default) if payload else default


def _assistant_transcript(payload: Optional[Dict[str, Any]]) -> str:
    """Rebuild the assistant transcript kept by the SearchR1 baseline
    (``payload["messages"]``) into a plain string for format checks."""
    messages = _payload_get(payload, "messages", [])
    parts = []
    for msg in messages:
        content = msg.content if hasattr(msg, "content") else msg.get("content", "")
        role = msg.role if hasattr(msg, "role") else msg.get("role", "")
        if role == "assistant" and content:
            parts.append(content)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# String-level Search-R1 scoring (ported from slime's qa_em_format.py)
# ---------------------------------------------------------------------------

_TAGS = ("think", "search", "information", "answer")


def is_valid_sequence(text: str, require_assistant_marker: bool = True) -> tuple:
    """Check a Search-R1 solution for balanced tags in a valid order.

    The slime reference additionally requires a ``<|im_start|>assistant``
    marker (its scoring input is ``prompt + response`` after chat
    templating); for trajectory-level checks set
    ``require_assistant_marker=False``.
    """
    if require_assistant_marker:
        assistant_match = re.search(r"<\|im_start\|>assistant\s*", text)
        if not assistant_match:
            return False, "Missing assistant marker"
        content = text[assistant_match.end() :]
    else:
        content = text

    for tag in _TAGS:
        if len(re.findall(f"<{tag}>", content)) != len(re.findall(f"</{tag}>", content)):
            return False, f"Mismatch in {tag} tags"

    parts = re.split(r"(</?(?:think|search|information|answer)>)", content)
    state = "start"  # start -> think -> search -> information -> think -> ... -> answer -> end
    for part in parts:
        if not part.strip():
            continue
        if re.match(r"</?(?:think|search|information|answer)>", part):
            if part == "<think>" and state in ["start", "information"]:
                state = "in_think"
            elif part == "</think>" and state == "in_think":
                state = "after_think"
            elif part == "<search>" and state == "after_think":
                state = "in_search"
            elif part == "</search>" and state == "in_search":
                state = "after_search"
            elif part == "<information>" and state == "after_search":
                state = "in_information"
            elif part == "</information>" and state == "in_information":
                state = "information"
            elif part == "<answer>" and state == "after_think":
                state = "in_answer"
            elif part == "</answer>" and state == "in_answer":
                state = "end"
            else:
                return False, f"Unexpected tag {part} in state {state}"
        elif state in ["in_think", "in_search", "in_information", "in_answer"]:
            pass  # content allowed inside tags
        elif state in ["start", "after_think", "after_search", "information"]:
            if part.strip():
                return False, f"Unexpected content '{part.strip()}' between tags (state: {state})"
        else:
            return False, f"Unexpected content in state {state}"

    if state != "end":
        return False, f"Incomplete sequence, ended in state {state}"
    return True, "Valid sequence format"


def extract_solution(solution_str: str) -> Optional[str]:
    """Extract the content of the last ``<answer>`` block.

    Note: slime's port returns None when there is exactly one match,
    which makes EM scoring impossible for well-formed single-answer
    solutions; here a single match is extracted normally.
    """
    matches = re.findall(r"<answer>(.*?)</answer>", solution_str, re.DOTALL)
    if not matches:
        return None
    return matches[-1].strip()


def extract_information_blocks(text: str) -> List[str]:
    return [
        match.strip()
        for match in re.findall(r"<information>(.*?)</information>", text, re.DOTALL)
    ]


def is_retrieval_correct(text: str, golden_answers: Sequence[str]) -> bool:
    for seq in extract_information_blocks(text):
        for golden_answer in golden_answers:
            if normalize_answer(golden_answer) in normalize_answer(seq):
                return True
    return False


def compute_score_em(
    solution_str: str,
    ground_truth: Any,
    *,
    structure_format_score: float = 0.2,
    final_format_score: float = 0.1,
    retrieval_score: float = 0.1,
    score: float = 1.0,
    format_score: Optional[float] = None,
) -> float:
    """Search-R1 EM + format shaping.

    The slime reference signature has a ``format_score`` argument that
    is never read (dead code); kept here as an alias for
    ``structure_format_score`` so the original call style still works,
    with explicit shaping parameters actually taking effect.
    """
    if format_score is not None:
        structure_format_score = format_score

    targets = _targets(ground_truth)
    is_valid_format, _ = is_valid_sequence(solution_str)
    retrieval_correct = is_valid_format and is_retrieval_correct(solution_str, targets)
    answer = extract_solution(solution_str)

    if answer is None:
        if is_valid_format:
            return structure_format_score + (retrieval_score if retrieval_correct else 0.0)
        return 0.0
    if any(em_match(answer, target) for target in targets):
        return score if is_valid_format else score - structure_format_score
    if is_valid_format:
        return structure_format_score + (retrieval_score if retrieval_correct else 0.0)
    return final_format_score


# ---------------------------------------------------------------------------
# SearchGym scoring (ported from SearchGym's utils/rewards.py)
# ---------------------------------------------------------------------------


def bool_mapping(s: str) -> str:
    """Map bool tokens to yes/no before scoring (SearchGym convention)."""
    if s == "True":
        return "yes"
    elif s == "False":
        return "no"
    return s


def _contains_chinese(text: str) -> bool:
    for char in text:
        if "一" <= char <= "鿿" or "㐀" <= char <= "䶿" or "豈" <= char <= "﫿":
            return True
    return False


def searchgym_normalize_text(text: str) -> str:
    """SearchGym's F1 pre-processing: punctuation -> spaces, collapse, lower."""
    for punct in string.punctuation:
        text = text.replace(punct, " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def searchgym_f1_score(answer_content: str, gt: str) -> float:
    """SearchGym's token-level F1 (set-based tokens; Chinese handled as
    character set + consecutive-number tokens)."""
    answer_content = searchgym_normalize_text(bool_mapping(answer_content))
    gt = searchgym_normalize_text(bool_mapping(gt))

    if _contains_chinese(gt):
        def parse_chinese_str(s):
            numbers = []
            for i, c in enumerate(s):
                if c.isdigit():
                    if i > 0 and s[i - 1].isdigit():
                        numbers[-1] = numbers[-1] + c
                    else:
                        numbers.append(c)
            for c in "0123456789，。 ,.-":
                s = s.replace(c, "")
            return set(list(s) + numbers)

        pred_tokens = parse_chinese_str(answer_content)
        gt_tokens = parse_chinese_str(gt)
    else:
        pred_tokens = set(answer_content.split())
        gt_tokens = set(gt.split())

    if not gt_tokens or not pred_tokens:
        return 0.0

    common_tokens = pred_tokens & gt_tokens
    precision = len(common_tokens) / len(pred_tokens)
    recall = len(common_tokens) / len(gt_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


# ---------------------------------------------------------------------------
# Trajectory-level rewards
# ---------------------------------------------------------------------------


class EMOutcomeReward(RewardFunction):
    """1.0 if the trajectory's final answer exactly matches any gold."""

    def __init__(self, gold_key: str = "gold", answer_key: str = "answer"):
        self._gold_key = gold_key
        self._answer_key = answer_key

    def outcome_reward(self, trajectory: Trajectory) -> float:
        prediction = _payload_get(trajectory.final_payload, self._answer_key, "")
        targets = _targets(_payload_get(trajectory.final_payload, self._gold_key, []))
        if not targets:
            return 0.0
        return 1.0 if any(em_match(str(prediction), target) for target in targets) else 0.0


class F1OutcomeReward(RewardFunction):
    """Best F1 between the trajectory's final answer and the golds."""

    def __init__(self, gold_key: str = "gold", answer_key: str = "answer"):
        self._gold_key = gold_key
        self._answer_key = answer_key

    def outcome_reward(self, trajectory: Trajectory) -> float:
        prediction = _payload_get(trajectory.final_payload, self._answer_key, "")
        targets = _targets(_payload_get(trajectory.final_payload, self._gold_key, []))
        if not targets:
            return 0.0
        return max(f1_score(str(prediction), target) for target in targets)


class FormatOutcomeReward(RewardFunction):
    """Fixed bonus when the trajectory produced a non-empty answer."""

    def __init__(self, score: float = 0.2, answer_key: str = "answer"):
        self._score = score
        self._answer_key = answer_key

    def outcome_reward(self, trajectory: Trajectory) -> float:
        answer = _payload_get(trajectory.final_payload, self._answer_key, "")
        return self._score if answer else 0.0


class SearchR1FormatReward(RewardFunction):
    """Fixed bonus when the assistant transcript follows the Search-R1
    tag protocol (``think -> search -> information -> ... -> answer``)."""

    def __init__(self, score: float = 0.2):
        self._score = score

    def outcome_reward(self, trajectory: Trajectory) -> float:
        transcript = _assistant_transcript(trajectory.final_payload)
        if not transcript:
            return 0.0
        valid, _ = is_valid_sequence(transcript, require_assistant_marker=False)
        return self._score if valid else 0.0
