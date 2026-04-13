# dataset.py

Handles loading training data from disk and feeding it to the model in batches. The model never sees raw text — by the time data reaches the training loop, everything is already integers.

There are two classes and one function here. `GuppyDataset` loads and tokenizes the data. `collate_fn` handles the awkward reality that sequences aren't all the same length. `get_dataloader` wires them together into a PyTorch `DataLoader` that the training loop iterates over.

---

## GuppyDataset

```python
class GuppyDataset(Dataset):
    def __init__(self, path: str, tokenizer_path: str, max_len: int = 512):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.samples = []

        with open(path) as f:
            for line in f:
                data = json.loads(line)
                ids = self.tokenizer.encode(data["text"]).ids
                if len(ids) > max_len:
                    ids = ids[:max_len]
                if len(ids) >= 2:
                    self.samples.append(ids)
```
Reads a JSONL file (one JSON object per line), tokenizes the `"text"` field of each, and stores the result as a list of integer lists. Two filters apply:

- Sequences longer than `max_len` are **truncated**, not discarded. You lose the end of the conversation but keep the beginning.
- Sequences shorter than 2 tokens are **discarded** — you need at least one input token and one target token to form a training pair.

The entire dataset is loaded into memory at init time. This is fine for 60K short sequences but would be a problem for a large dataset.

```python
def __getitem__(self, idx):
    ids = self.samples[idx]
    x = ids[:-1]
    y = ids[1:]
    return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)
```
The key insight of next-token prediction training: `x` is the token sequence with the last token removed, `y` is the same sequence with the first token removed. They're offset by one position.

For a sequence `[1, 42, 77, 318, 2]`:
```
x = [1,  42,  77, 318]   ← inputs
y = [42,  77, 318,   2]  ← targets
```
At every position, the model sees `x[i]` and must predict `y[i]`. In one forward pass it trains on all positions simultaneously — predicting token 42 given token 1, predicting token 77 given tokens 1+42, and so on.

---

## collate_fn

```python
def collate_fn(batch, pad_id=0):
    xs, ys = zip(*batch)
    max_len = max(len(x) for x in xs)
    padded_x = torch.full((len(xs), max_len), pad_id, dtype=torch.long)
    padded_y = torch.full((len(ys), max_len), pad_id, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        padded_x[i, :len(x)] = x
        padded_y[i, :len(y)] = y
    return padded_x, padded_y
```
PyTorch requires all sequences in a batch to be the same length so they can be stacked into a rectangular tensor. But conversations vary in length. `collate_fn` solves this by padding shorter sequences with `pad_id` (0) up to the length of the longest sequence in the batch.

For example, three sequences of length 5, 8, and 3 become three sequences of length 8, with 0s filling the gaps at the end.

This padding is harmless because the loss function uses `ignore_index=0` in `model.py` — pad positions don't contribute to the loss and the model doesn't learn anything from them.

- **Why pad to the longest in the batch, not to `max_seq_len`?** Efficiency. If most sequences are short, padding everything to 128 wastes computation. Padding to the batch maximum is a standard optimization.

---

## get_dataloader

```python
def get_dataloader(path, tokenizer_path, max_len=512, batch_size=32, shuffle=True):
    dataset = GuppyDataset(path, tokenizer_path, max_len)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        collate_fn=collate_fn, num_workers=0, pin_memory=True,
    )
```
Wraps `GuppyDataset` in a PyTorch `DataLoader`, which handles shuffling, batching, and calling `collate_fn` automatically.

- **`shuffle=True`** for training, `False` for eval. Shuffling prevents the model from learning the order of the dataset rather than the content.
- **`num_workers=0`** — data loading happens on the main thread, not in parallel background workers. Safe and simple; fast enough since sequences are already tokenized and in memory.
- **`pin_memory=True`** — allocates data in pinned (page-locked) CPU memory, which speeds up the transfer to GPU. Has no effect on CPU-only training.
