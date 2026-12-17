# Fine-tuning a small LLM for text-to-SQL

A minimal experiment: does fine-tuning make a small open-source model better at
turning a table schema and an English question into a SQL query?

| | |
|---|---|
| Model | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (1.5 billion parameters) |
| Dataset | [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) |
| Method | LoRA, using Apple's [`mlx-lm`](https://github.com/ml-explore/mlx-lm) |
| Hardware | Any Apple Silicon Mac |

The whole project is three files: [prepare_data.py](prepare_data.py),
[lora_config.yaml](lora_config.yaml) and [evaluate.py](evaluate.py).

## Results

Measured on 200 test questions the model never saw during training.

| | Exact match | Valid SQL |
|---|---|---|
| Base model | 48.5% | 90.5% |
| Fine-tuned | 76.5% | 96.0% |

Training took 17.5 minutes on an M3 Max (36 GB). Each evaluation takes under a minute.

Validation loss fell from 1.308 before training to 0.056 after 600 steps.
Fine-tuning fixed 64 of the 200 test questions and broke 8.

## Step 0: Setup

The virtual environment lives outside this folder so that Dropbox does not sync
gigabytes of packages. Model weights download to `~/.cache/huggingface`.

```bash
python3 -m venv ~/.venvs/finetuning
source ~/.venvs/finetuning/bin/activate
pip install -r requirements.txt
```

## Step 1: Prepare the data

```bash
python prepare_data.py
```

Each dataset row has a schema (`context`), a `question` and the correct SQL
(`answer`). The script turns each row into a three-message conversation:

```
system:    You translate questions into SQL. Reply with one SQL query and nothing else.
user:      CREATE TABLE table_24463470_1 (unlock_order INTEGER, circuit VARCHAR)

           What is the lowest unlock order for the athens circuit?
assistant: SELECT MIN(unlock_order) FROM table_24463470_1 WHERE circuit = "Athens"
```

Fine-tuning a chat model means showing it many conversations like this, where
the assistant message is the answer you wish it had given.

The rows are shuffled and split three ways:

| File | Rows | Used for |
|---|---|---|
| `data/train.jsonl` | 5,000 | The model learns from these |
| `data/valid.jsonl` | 200 | Watching progress during training |
| `data/test.jsonl` | 200 | The final score, before and after |

Keeping the test rows out of training is what makes the comparison honest.
Otherwise the model could score well by memorising answers.

## Step 2: Measure the base model

```bash
python evaluate.py
```

Always measure before you train, or you cannot tell what training bought you.
The script gives the model each test conversation without the assistant message,
lets it write its own answer, and scores it two ways:

- **Exact match.** The prediction equals the reference query after ignoring
  case, whitespace, quote style and a trailing semicolon.
- **Valid SQL.** The prediction runs without error in an empty SQLite database
  built from the schema.

Every prediction is saved to `results/base.jsonl`. Read some of them. You will
see that the base model already writes reasonable SQL, and that many misses are
about style: it adds column aliases, uses different capitalisation in values,
or wraps the query in a Markdown code block.

### What these metrics cannot tell you

The dataset has schemas but no table rows, so we cannot check whether a query
returns the right *result*. Exact match is strict: a correct query written
differently from the reference counts as wrong. Some of the gain from
fine-tuning is therefore the model learning this dataset's habits, not SQL
itself. That is still a real effect of fine-tuning, and often the reason people
do it, but it is worth knowing what the number means.

## Step 3: Fine-tune

```bash
mlx_lm.lora -c lora_config.yaml
```

### What LoRA is

The model has 1.5 billion weights. Updating all of them needs a lot of memory
and produces a full-size copy of the model. LoRA (low-rank adaptation) freezes
every original weight and adds a pair of small matrices next to some of the
layers. Only those small matrices are trained. Here that is 5.3 million
weights, 0.34% of the model, and the result is a 21 MB file in `adapters/`.

### What the settings mean

All of them are in [lora_config.yaml](lora_config.yaml).

| Setting | Value | Meaning |
|---|---|---|
| `iters` | 600 | Number of training steps |
| `batch_size` | 8 | Examples per step. 600 x 8 = 4,800, about one pass over the data |
| `learning_rate` | 1e-4 | How big each update is |
| `num_layers` | 16 | How many of the model's 28 blocks get adapters, counted from the output end |
| `rank` | 8 | Size of the small matrices. Higher means more capacity and more weights |
| `scale` | 20.0 | How strongly the adapter's output is added to the frozen layer's output |
| `mask_prompt` | true | Only the SQL answer counts towards the loss, not the schema and question |

### Reading the output

```
  iter   train_loss     tok/s     tokens
     1    val 1.308    12.54s
    20    0.234 ▼      192      4.4k
    40    0.152 ▼      238      8.8k
   ...
   100    val 0.095    13.86s
```

**Loss** measures how surprised the model is by the correct answer, token by
token. Lower is better. Train loss is measured on the batch just used, and
`val` loss on the validation file.

Two things to look for:

- Both losses fall quickly and then flatten. Most of the learning happens in
  the first 100 steps.
- Validation loss stays close to train loss. If train loss kept falling while
  validation loss rose, the model would be memorising the training rows
  (overfitting), and you would stop earlier.

## Step 4: Measure the fine-tuned model

```bash
python evaluate.py adapters
```

Same script, same 200 questions. The only difference is that the adapter is
loaded on top of the base model. Predictions go to `results/tuned.jsonl`.

Read the remaining misses too. Several are cases where the reference answer is
itself questionable, for example a question asking for "higher than 2" whose
reference query says `< 2`. Public datasets are noisy, which puts a ceiling on
exact match that no amount of training will lift.

## Things to try next

Change one value, retrain, re-evaluate, and compare.

- **Training set size.** In `prepare_data.py`, use 500 or 20,000 training rows
  (adjust `iters` to keep about one pass). How little data is enough?
- **LoRA rank.** Try 2 and 32. Does capacity matter for this task?
- **Training length.** Set `iters` to 100. The loss curve suggests most of the
  gain arrives early; does the score agree?
- **Model size.** Swap in `mlx-community/Qwen2.5-3B-Instruct-4bit` in both the
  config and `evaluate.py`. Is a bigger base model better before training?
  After?
