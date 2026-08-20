"""Build slime-format parquet from SearchGym's stage1/stage2 jsonl.

The SearchGym dataset (hkuzxc/SearchGym-test-data) ships
``mini_wiki_train/stage{1,2}/stage{1,2}_train.jsonl`` with fields
question/answer/path_type/path_length/...; this converts them to the
slime schema (prompt = system + user chat messages, reward_model label
column) so they can be consumed with ``--input-key prompt
--label-key reward_model --apply-chat-template``.

Example:
    python experiments/prepare_searchgym_data.py \
        --data-dir $BASE/SearchGym-test-data/mini_wiki_train \
        --stage 1 \
        --local-dir $BASE/data/searchgym \
        --max-samples 200
"""

import argparse
import json
import os

import datasets

# duplicated from experiments/slime_generate_searchgym.py so that data
# preparation stays independent of the slime training environment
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


def build_dataset(data_dir: str, stage: int, max_samples=None, seed=42):
    rows = []
    train_path = os.path.join(data_dir, f"stage{stage}", f"stage{stage}_train.jsonl")
    with open(train_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples is not None and len(rows) >= max_samples:
                break
            item = json.loads(line)
            rows.append(
                {
                    "id": str(item["id"]),
                    "path_type": item.get("path_type", ""),
                    "path_length": int(item.get("path_length", 0)),
                    "question": item["question"],
                    "prompt": [
                        {"role": "system", "content": SEARCHGYM_SYSTEM_PROMPT},
                        {"role": "user", "content": item["question"]},
                    ],
                    "ability": "fact-reasoning",
                    "reward_model": {
                        "style": "rule",
                        # question/path_description feed the OPSD privileged
                        # teacher prompt (experiments/opsd.py); the F1 reward
                        # only reads target.
                        "ground_truth": {
                            "target": [str(item["answer"])],
                            "question": item["question"],
                            "path_description": item.get("path_description", ""),
                        },
                    },
                }
            )
    dataset = datasets.Dataset.from_list(rows)
    return dataset.shuffle(seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="directory containing stage1/ and stage2/")
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True)
    parser.add_argument("--local-dir", required=True, help="output directory")
    parser.add_argument("--max-samples", type=int, default=None, help="cap rows (smoke runs)")
    parser.add_argument("--train-file", default="train.parquet")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = build_dataset(args.data_dir, args.stage, args.max_samples, args.seed)
    os.makedirs(args.local_dir, exist_ok=True)
    out_path = os.path.join(args.local_dir, args.train_file)
    dataset.to_parquet(out_path)
    print(f"wrote {len(dataset)} rows (stage{args.stage}) -> {out_path}")


if __name__ == "__main__":
    main()
