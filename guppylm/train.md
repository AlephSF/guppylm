# train.py

The training loop. This is where the model actually learns — it reads batches of tokenized conversations, runs them through the model, measures how wrong the predictions were, and nudges the weights in the direction that makes them less wrong. Repeated 10,000 times.

Run via:
```bash
python -m guppylm train
```

Expects `data/train.jsonl`, `data/eval.jsonl`, and `data/tokenizer.json` to already exist (produced by `python -m guppylm prepare`). Writes checkpoints to `checkpoints/`.

---

## `get_device()`

```python
def get_device(config):
    if config.device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(config.device)
```

Picks the best available hardware. Priority order: CUDA (NVIDIA GPU) → MPS (Apple Silicon) → CPU. MPS is checked with `hasattr` first because older PyTorch versions don't have the `mps` backend at all and would crash on the attribute access.

Training on CPU is slow but works. On a T4 GPU in Colab, 10K steps takes about 5 minutes. On CPU it would take hours.

---

## `get_lr()` — cosine learning rate schedule

```python
def get_lr(step, config):
    if step < config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps)
    coeff = 0.5 * (1 + math.cos(math.pi * progress))
    return config.min_lr + (config.learning_rate - config.min_lr) * coeff
```

The learning rate is not fixed — it changes every step according to a schedule with two phases:

**Warmup (steps 0–200):** The learning rate ramps linearly from 0 up to `learning_rate`. This protects against instability at the very start of training, when weights are random and gradients can be large and erratic. Jumping straight to the full learning rate can cause loss to spike or diverge before the model has found any structure.

**Cosine decay (steps 200–10000):** After warmup, the learning rate follows the shape of a cosine curve — it starts at `learning_rate` (0.0003), decreases slowly at first, accelerates through the middle, then slows again as it approaches `min_lr` (0.00003). This shape is preferred over linear decay because it spends more time at higher learning rates (when there's still a lot to learn) and eases smoothly into the final fine-tuning phase.

The cosine formula `0.5 * (1 + cos(π * progress))` produces a value that starts at 1.0 when `progress=0` and reaches 0.0 when `progress=1.0`. Multiplying by the LR range and adding `min_lr` maps that to the actual learning rate bounds.

---

## `evaluate()`

```python
@torch.no_grad()
def evaluate(model, loader, device, max_batches=50):
    model.eval()
    total_loss, n = 0, 0
    for x, y in loader:
        if n >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
        n += 1
    model.train()
    return total_loss / max(1, n)
```

Computes average loss on the eval set without updating any weights.

- **`@torch.no_grad()`** — tells PyTorch not to track operations for backpropagation. This saves memory and speeds things up significantly since gradient tracking has overhead even when you don't use it.
- **`model.eval()`** — puts the model in evaluation mode, which disables dropout. During training, dropout randomly zeros activations to prevent overfitting. During evaluation you want deterministic output, so you turn it off. `model.train()` at the end turns it back on.
- **`max_batches=50`** — only evaluates 50 batches rather than the full eval set. This is a speed tradeoff: exact eval loss isn't necessary, just a reliable estimate. 50 batches is enough to get a stable number.

---

## `train()` — the main loop

### Setup

```python
mc = GuppyConfig()
tc = TrainConfig()
device = get_device(tc)
torch.manual_seed(tc.seed)
```

Creates default configs, picks a device, and sets the random seed for reproducibility. The seed controls weight initialization and data shuffling — the same seed means the same training run every time.

```python
model = GuppyLM(mc).to(device)
train_loader = get_dataloader("data/train.jsonl", tokenizer_path, ...)
eval_loader  = get_dataloader("data/eval.jsonl",  tokenizer_path, ...)
```

Builds the model and both data loaders. `.to(device)` moves all model parameters from CPU to GPU memory if a GPU is available.

```python
optimizer = torch.optim.AdamW(
    model.parameters(), lr=tc.learning_rate,
    weight_decay=tc.weight_decay, betas=(0.9, 0.95),
)
```

AdamW is the standard optimizer for transformers. It adapts the learning rate for each individual weight based on a running estimate of how much that weight's gradient has been changing. `betas=(0.9, 0.95)` controls how quickly those estimates update — 0.9 for the gradient mean, 0.95 for the gradient variance. These are slightly different from Adam's defaults (0.9, 0.999) and are commonly used for language model training.

```python
use_amp = device.type == "cuda"
scaler = torch.amp.GradScaler("cuda") if use_amp else None
```

AMP (Automatic Mixed Precision) is a CUDA-only optimization. It runs some operations in float16 (half precision) instead of float32, which roughly doubles throughput on modern GPUs. The `GradScaler` compensates for float16's limited numeric range by scaling loss values up before backprop and back down before the optimizer step, preventing gradients from underflowing to zero.

### The training step

The inner loop runs the same sequence every step:

```python
lr = get_lr(step, tc)
for pg in optimizer.param_groups:
    pg["lr"] = lr
```

Manually set the learning rate each step. PyTorch doesn't have a built-in cosine warmup scheduler that matches this exact shape, so it's implemented by hand and injected directly into the optimizer's parameter groups.

```python
# With AMP (CUDA):
with torch.amp.autocast("cuda"):
    _, loss = model(x, y)
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
scaler.step(optimizer)
scaler.update()

# Without AMP (CPU/MPS):
_, loss = model(x, y)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
optimizer.step()
```

Six things happen in order every step:

1. **Forward pass** — run the batch through the model, get loss back
2. **Backward pass** (`loss.backward()`) — compute gradients for every weight via backpropagation
3. **Unscale** (AMP only) — undo the loss scaling before gradient clipping
4. **Gradient clipping** — if the total gradient magnitude exceeds `grad_clip` (1.0), scale all gradients down proportionally. Prevents a single bad batch from causing a catastrophic weight update.
5. **Optimizer step** — update every weight using its gradient and the AdamW rules
6. **Zero gradients** — clear gradients so they don't accumulate into the next step. `set_to_none=True` is slightly faster than zeroing — it frees the memory entirely rather than filling it with zeros.

### Checkpointing

Three checkpoint files are written:

```python
# Every eval_interval steps, if eval loss improved:
torch.save({
    "step": step, "model_state_dict": model.state_dict(),
    "config": vars(mc), "eval_loss": el,
}, "checkpoints/best_model.pt")

# Every save_interval steps:
torch.save({...}, f"checkpoints/step_{step}.pt")

# After training ends:
torch.save({..., "train_losses": losses}, "checkpoints/final_model.pt")
```

- **`best_model.pt`** — the checkpoint with the lowest eval loss seen so far. This is what inference loads by default. It's overwritten each time eval loss improves.
- **`step_N.pt`** — periodic snapshots every 500 steps. Useful if you want to compare behavior at different points in training, or recover from a crash.
- **`final_model.pt`** — the state at the very last step, regardless of whether it's the best. Also includes the full list of training losses, which you can plot to see the learning curve.

`model.state_dict()` is a dictionary mapping each layer's name to its weight tensor — just the numbers, no architecture. That's why `config` is also saved alongside it: loading the checkpoint later requires knowing what shape the model was so it can be reconstructed before the weights are loaded in.
