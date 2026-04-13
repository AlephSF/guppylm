# prepare_data.py

Bridges data generation and model training. It calls `generate_data.py` to produce the raw conversations, then trains a custom tokenizer on that corpus and saves it to disk. After this script runs, everything in `data/` is ready for the training loop.

Run via:
```bash
python -m guppylm prepare
```

---

## What is a tokenizer and why train one?

Before a model can read text, text has to be converted into numbers. A tokenizer is the thing that does that conversion — it splits a string into pieces ("tokens") and maps each piece to an integer ID.

You could tokenize character by character (simple, but inefficient — "hello" becomes 5 tokens) or word by word (but then punctuation, capitalization, and rare words all cause problems). BPE (Byte Pair Encoding) is a middle ground: it starts at the character level and learns to merge frequent character sequences into single tokens. Common words like "water" become one token; rare words get split into pieces.

The reason we train our own tokenizer rather than reusing one from GPT or another model: Guppy's vocabulary is narrow and specific. A general-purpose tokenizer trained on the internet would waste many of its 4096 token slots on words Guppy never says. Training on Guppy's corpus ensures the vocabulary is tuned to fish talk — words like "gills", "flakes", and "guppy" get their own token rather than being split up.

---

## Special tokens

```python
SPECIAL_TOKENS = [
    "<pad>",         # 0
    "<|im_start|>",  # 1
    "<|im_end|>",    # 2
]
```

These three tokens are reserved before BPE training begins, so they always get IDs 0, 1, and 2. The BPE algorithm then fills in IDs 3–4095 with whatever character merges it discovers.

- `<pad>` (0) — used to pad shorter sequences to match the longest one in a batch. The loss function ignores it.
- `<|im_start|>` (1) — marks the beginning of a conversation turn (user or assistant).
- `<|im_end|>` (2) — marks the end of a turn. The model learns to predict this when it's done responding, which is how generation knows to stop.

These IDs must match the `pad_id`, `bos_id`, and `eos_id` in `GuppyConfig`. If you change the order here, the model will misinterpret every conversation.

---

## `train_tokenizer()`

```python
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
```

Three components working together:

**`models.BPE()`** — the core algorithm. It scans the training corpus, finds the most frequent pair of adjacent tokens, merges them into a new token, and repeats until it reaches `vocab_size`. The result is a vocabulary where common sequences are single tokens and rare sequences are split.

**`ByteLevel` pre-tokenizer** — before BPE runs, this converts every byte of text into a visible character (using a mapping similar to UTF-8 escaping). This means the tokenizer can handle any Unicode input without special handling — even emoji or non-English characters won't crash it, they'll just tokenize into multiple byte-level pieces. `add_prefix_space=False` means words at the start of a line don't get a leading space added.

**`ByteLevel` decoder** — the reverse operation. When converting token IDs back to text during inference, this undoes the byte-level encoding so you get back readable strings.

```python
trainer = trainers.BpeTrainer(
    vocab_size=vocab_size,       # 4096 total tokens
    special_tokens=SPECIAL_TOKENS,
    show_progress=True,
    min_frequency=2,             # ignore character pairs that appear only once
)
tokenizer.train_from_iterator(texts, trainer)
```

`min_frequency=2` means a character pair must appear at least twice in the corpus to be considered for merging. This prevents the tokenizer from creating tokens for one-off typos or unique strings.

```python
tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
tokenizer.save(save_path)
```

The post-processor handles offset alignment for the encoded tokens (relevant if you're doing span-level tasks — not critical here, but standard practice). The tokenizer is saved as a single JSON file that the training and inference code can load with `Tokenizer.from_file()`.

---

## `prepare()`

```python
def prepare(data_dir="data", n_samples=60000, eval_ratio=0.05):
    # 1. Generate data
    from .generate_data import generate_dataset
    generate_dataset(n_samples, eval_ratio)

    # 2. Read back all samples for tokenizer training
    texts = []
    for name in ["data/train.jsonl", "data/eval.jsonl"]:
        ...
        texts.append(json.loads(line)["text"])

    # 3. Train tokenizer
    tokenizer = train_tokenizer(texts, tokenizer_path)
```

Three sequential steps:

1. **Generate** — calls `generate_dataset()` which writes `data/train.jsonl` and `data/eval.jsonl`
2. **Read back** — loads the `"text"` field from every line of both files into a list of strings. Both train and eval are included so the tokenizer learns from the full vocabulary, not just the training split. (The tokenizer isn't being trained to predict — it's just learning what tokens exist, so seeing eval data doesn't cause leakage.)
3. **Train tokenizer** — runs BPE on all 60K formatted conversations and saves `data/tokenizer.json`

```python
    test = "<|im_start|>user\nhi guppy<|im_end|>"
    ids = tokenizer.encode(test).ids
    decoded = tokenizer.decode(ids)
    print(f"  Input:   {test}")
    print(f"  Tokens:  {len(ids)} ids")
    print(f"  Decoded: {decoded}")
```

A quick sanity check at the end. It encodes a simple conversation turn and decodes it back, verifying that the round-trip produces the original string. If the special tokens are broken or the decoder is misconfigured, this will show garbage output immediately rather than letting a bad tokenizer silently corrupt training.
