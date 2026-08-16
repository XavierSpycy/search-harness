import re
import string

from search_harness.llm import BaseClient, Message


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = re.sub(rf"[{string.punctuation}]", " ", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def em_match(prediction: str, gold: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(gold) else 0.0


def f1_score(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return 1.0 if pred_tokens == gold_tokens else 0.0
    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


LLM_JUDGE_PROMPT = "判断预测答案和参考答案是否表达了相同的意思。只输出 yes 或 no。"


async def llm_judge(client: BaseClient, prediction: str, gold: str) -> float:
    response = await client.chat(
        messages=[
            Message.system(LLM_JUDGE_PROMPT),
            Message.user(f"预测答案：{prediction}\n参考答案：{gold}"),
        ],
    )
    return 1.0 if "yes" in (response.content or "").strip().lower() else 0.0
