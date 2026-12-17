"""Download the dataset and write train / validation / test files.

    python prepare_data.py
"""
import json
from pathlib import Path

from datasets import load_dataset

SYSTEM = "You translate questions into SQL. Reply with one SQL query and nothing else."


def to_chat(row):
    """Turn one dataset row into a conversation: the format the trainer reads."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{row['context']}\n\n{row['question']}"},
            {"role": "assistant", "content": row["answer"]},
        ]
    }


rows = load_dataset("b-mc2/sql-create-context", split="train").shuffle(seed=0)

splits = {
    "train": rows.select(range(0, 5000)),
    "valid": rows.select(range(5000, 5200)),
    "test": rows.select(range(5200, 5400)),
}

Path("data").mkdir(exist_ok=True)
for name, split in splits.items():
    with open(f"data/{name}.jsonl", "w") as f:
        for row in split:
            f.write(json.dumps(to_chat(row)) + "\n")
    print(f"{name}: {len(split)} rows")

print("\nExample:")
print(json.dumps(to_chat(splits["train"][0]), indent=2))
