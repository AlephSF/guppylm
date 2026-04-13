# generate_data.py

Generates the synthetic training data that Guppy learns from. It produces 60K single-turn conversations across 60 topics using template composition — picking randomly from pools of words and sentence fragments to assemble responses. Most of the file is vocabulary lists and response templates; the actual assembly logic is small.

The output is four JSONL files written to `data/`:
- `train.jsonl` / `eval.jsonl` — ChatML-formatted text, used by the training pipeline
- `train_openai.jsonl` / `eval_openai.jsonl` — OpenAI message format, for fine-tuning experiments

---

## Building blocks

Four small helper functions power everything:

```python
def pick(lst):
    return random.choice(lst)
```
Pick one item at random from a list. Used constantly throughout every template.

```python
def pick_n(lst, n):
    return random.sample(lst, min(n, len(lst)))
```
Pick `n` unique items. Used when a response references multiple distinct things (e.g. two different tank objects).

```python
def maybe(text, p=0.5):
    return text if random.random() < p else ""
```
Include a phrase with probability `p`, otherwise return an empty string. Used to make some sentence parts optional, so not every response has the same structure.

```python
def join_sentences(*parts):
    return " ".join(p.strip() for p in parts if p.strip()).strip()
```
Joins multiple sentence fragments into one string, skipping any that are empty. This is what makes `maybe()` useful — empty parts just disappear cleanly.

---

## Vocabulary pools

Constants defined at the top of the file — lists of words and phrases that get randomly sampled inside templates:

| Pool | Examples |
|---|---|
| `TANK_OBJECTS` | "rock", "plant", "castle", "moss ball", "shipwreck" |
| `TANK_SPOTS` | "near the rock", "behind the plant", "in my favorite spot" |
| `FOOD_TYPES` | "flakes", "bloodworms", "brine shrimp", "the crunchy ones" |
| `WATER_DESCRIPTIONS` | "clear", "fresh", "a little cloudy", "just right" |
| `ACTIVITIES` | "swimming in circles", "chasing my tail", "trying to eat a bubble" |
| `FEELINGS` | "good", "a little hungry", "curious", "comfortable" |
| `HUMAN_THINGS` | "politics", "email", "wifi", "cryptocurrency", "a password" |
| `BODY_PARTS` | "fins", "tail", "gills", "scales", "belly" |

Adding items to these pools increases variety in every template that uses them without writing any new template code.

---

## Template generators

The file defines two generator functions per topic: one for the user side, one for Guppy's response. They follow a consistent pattern — pick from a list of starters, middles, and extras, then join them.

For example, a greeting response is built from three layers:

```python
def _guppy_greeting():
    openers = ["hello.", "hi.", "oh hello.", ...]
    middles = [
        f"i was just {pick(ACTIVITIES)}.",
        f"the water is {pick(WATER_DESCRIPTIONS)} today.",
        f"i just found a nice spot {pick(TANK_SPOTS)}.",
        ...
    ]
    extras = [
        f"i blew some bubbles earlier.",
        f"the {pick(WATER_THINGS)} feels nice.",
        "",  # empty string = no extra sentence, 50% of the time
        "",
    ]
    return join_sentences(pick(openers), pick(middles), pick(extras))
```

The empty strings in `extras` are intentional — they make the extra sentence optional without needing an explicit `maybe()` call. When `pick()` lands on `""`, `join_sentences` drops it silently.

The user side is simpler — just a flat list of possible messages:

```python
def _user_greeting():
    greetings = ["hi guppy", "hello little fish", "hey guppy", ...]
    return pick(greetings)
```

### The `_topic()` shorthand

For simpler topics where Guppy's responses don't need the multi-layer starter/middle/extra structure, there's a helper that creates a generator from flat lists:

```python
def _topic(user_msgs, guppy_templates, category):
    def gen():
        return _make_sample(pick(user_msgs), pick(guppy_templates), category)
    return gen

gen_bubbles = _topic(
    ["do you like bubbles", "look at those bubbles", ...],
    ["bubbles are great. i swim through them...", "i love bubbles. they go up...", ...],
    "bubbles",
)
```

Most of the 60 topics use `_topic()`. The 10 "core" topics (greeting, food, temperature, etc.) use the full layered generator pattern because they need more structural variety.

---

## Output format

Each raw sample is an intermediate dict:

```python
def _make_sample(user_msg, guppy_msg, category):
    return {"input": user_msg, "output": guppy_msg, "category": category}
```

Before writing to disk, it gets formatted into ChatML:

```python
def format_sample(s):
    return (
        f"<|im_start|>user\n{s['input']}<|im_end|>\n"
        f"<|im_start|>assistant\n{s['output']}<|im_end|>"
    )
```

That formatted string becomes the `"text"` field in each JSONL line — the exact string the tokenizer will train on and that the model will learn to predict.

---

## Dataset assembly

```python
def generate_dataset(n_samples=60000, eval_ratio=0.05):
    topics = [gen_greeting, gen_food, gen_bubbles, ...]  # all 60 generators
    w = 1.0 / len(topics)
```

All 60 topics get equal weight — roughly 1000 samples each. The dataset is shuffled, then split: 5% (3K) goes to `eval.jsonl`, 95% (57K) goes to `train.jsonl`.

A few things worth noting:

- **`random.seed(42)` at module level** — the seed is set when the file is imported, not inside `generate_dataset`. This means every run produces exactly the same dataset, which is important for reproducibility. To get a different dataset, change the seed at the top of the file.
- **Uniqueness** — the script prints how many unique outputs were generated. With ~60 templates each containing many vocab combinations, most of the 60K outputs are distinct even though they all come from the same templates.
- **No deduplication** — if two calls to the same generator happen to pick the same words, the duplicate stays in the dataset. At 60K samples this is rare and not worth filtering.
- **Two formats** — the `_openai.jsonl` files are written alongside the training files. These aren't used by this project's training pipeline but make it easy to fine-tune a larger model (e.g. GPT-3.5) on the same data for comparison.
