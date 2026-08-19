"""Build the slime-format training parquet from FlashRAG QA datasets.

Mirrors the data schema produced by Search-R1's
``scripts/data_process/qa_search_train_merge.py`` (prompt column with the
Search-R1 ``make_prefix`` template, ``reward_model`` label column) so the
parquet can be consumed by slime with ``--input-key prompt
--label-key reward_model --apply-chat-template``.

Example:
    python experiments/prepare_data.py \
        --local-dir /root/autodl-fs/data/nq_hotpotqa_train \
        --data-sources nq,hotpotqa \
        --max-samples 200
"""

import argparse

import datasets


def make_prefix(question: str) -> str:
    """The Search-R1 base template. Must instruct ``<think>`` first:
    the format reward state machine requires it (see is_valid_sequence
    in experiments/rewards.py)."""
    return (
        "Answer the given question. "
        "You must conduct reasoning inside <think> and </think> first every time you get new information. "
        "After reasoning, if you find you lack some knowledge, you can call a search engine by "
        "<search> query </search> and it will return the top searched results between "
        "<information> and </information>. "
        "You can search as many times as your want. "
        "If you find no further external knowledge needed, you can directly provide the answer inside "
        "<answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. "
        f"Question: {question}\n"
    )


def build_dataset(data_sources, max_samples=None, seed=42):
    rows = []
    for data_source in data_sources:
        dataset = datasets.load_dataset("RUC-NLPIR/FlashRAG_datasets", data_source)
        split = dataset["train"]
        if max_samples is not None:
            split = split.select(range(min(max_samples, len(split))))
        for example in split:
            question = example["question"].strip()
            if question[-1] != "?":
                question += "?"
            rows.append(
                {
                    "data_source": data_source,
                    "prompt": [{"role": "user", "content": make_prefix(question)}],
                    "ability": "fact-reasoning",
                    "reward_model": {
                        "style": "rule",
                        "ground_truth": {"target": example["golden_answers"]},
                    },
                }
            )
    all_dataset = datasets.Dataset.from_list(rows)
    return all_dataset.shuffle(seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", required=True, help="output directory")
    parser.add_argument("--data-sources", default="nq,hotpotqa", help="comma-separated FlashRAG dataset names")
    parser.add_argument("--max-samples", type=int, default=None, help="cap per source (smoke runs)")
    parser.add_argument("--train-file", default="train.parquet")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sources = [s.strip() for s in args.data_sources.split(",") if s.strip()]
    dataset = build_dataset(sources, args.max_samples, args.seed)
    import os

    os.makedirs(args.local_dir, exist_ok=True)
    out_path = f"{args.local_dir}/{args.train_file}"
    dataset.to_parquet(out_path)
    print(f"wrote {len(dataset)} rows ({args.data_sources}) -> {out_path}")


if __name__ == "__main__":
    main()
