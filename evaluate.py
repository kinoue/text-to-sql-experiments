"""Score a model on the test set.

    python evaluate.py            # base model
    python evaluate.py adapters   # base model + the fine-tuned LoRA adapter
"""
import json
import sqlite3
import sys
from pathlib import Path

from mlx_lm import generate, load

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

adapter = sys.argv[1] if len(sys.argv) > 1 else None
model, tokenizer = load(MODEL, adapter_path=adapter)


def normalize(sql):
    """Remove differences that do not change what the query means."""
    return " ".join(sql.lower().replace('"', "'").rstrip("; ").split())


def runs(schema, sql):
    """True if the query executes against an empty database with this schema."""
    db = sqlite3.connect(":memory:")
    try:
        db.executescript(schema)
        db.execute(sql)
        return True
    except sqlite3.Error:
        return False


results = []
for line in open("data/test.jsonl"):
    system, user, assistant = json.loads(line)["messages"]
    schema, question = user["content"].split("\n\n")
    reference = assistant["content"]

    # Build the prompt without the answer, and let the model write the answer.
    prompt = tokenizer.apply_chat_template([system, user], add_generation_prompt=True)
    prediction = generate(model, tokenizer, prompt=prompt, max_tokens=100)

    results.append({
        "question": question,
        "schema": schema,
        "reference": reference,
        "prediction": prediction,
        "exact_match": normalize(prediction) == normalize(reference),
        "valid_sql": runs(schema, prediction),
    })

n = len(results)
print(f"Exact match: {sum(r['exact_match'] for r in results) / n:.1%}")
print(f"Valid SQL:   {sum(r['valid_sql'] for r in results) / n:.1%}")

Path("results").mkdir(exist_ok=True)
name = "tuned" if adapter else "base"
with open(f"results/{name}.jsonl", "w") as f:
    for r in results:
        f.write(json.dumps(r) + "\n")
