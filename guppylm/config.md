# config.py

Defines two plain Python dataclasses that act as containers for settings. Nothing runs when this file is imported — it just holds numbers. Every other module imports from here rather than hardcoding values.

- **`GuppyConfig`** — the model's shape. These numbers determine the size and structure of the neural network.
- **`TrainConfig`** — controls how training runs. Nothing here affects what the model looks like, only how it learns.

---

## GuppyConfig

```python
vocab_size: int = 4096
```
The model knows 4096 different tokens (think: word-pieces). Every token is represented as a number 0–4095.

- **Higher** — finer-grained tokenization; common words get their own token rather than being split into pieces. Improves output quality for a richer vocabulary but increases model size (the embedding table grows) and requires more data to train each token well.
- **Lower** — more aggressive splitting; even common words get broken into fragments, which wastes context window space and makes the model work harder. Below ~1K you'd start seeing garbled output.
- **Constraint** — must match the tokenizer trained in `prepare_data.py`. Changing this after training the tokenizer breaks everything.

```python
max_seq_len: int = 128
```
The longest sequence the model can process. Guppy can only "see" 128 tokens at a time — this is why multi-turn chat degrades.

- **Higher** — the model can handle longer conversations and more context, but memory usage grows quadratically with sequence length (attention compares every token to every other token). 256 would roughly 4× the attention memory.
- **Lower** — faster and cheaper, but the model starts forgetting the beginning of even short conversations.
- **Constraint** — must be set before training. The positional embedding table has exactly `max_seq_len` rows; feeding a longer sequence at inference time will crash.

```python
d_model: int = 384
```
Every token gets represented as a list of 384 numbers (a vector). This is the model's internal "working memory" size for each token position.

- **Higher** — richer representations, more expressive model, more parameters. GPT-2 small uses 768; GPT-3 uses 12288. Scaling this up is the primary lever for making a more capable model.
- **Lower** — fewer parameters, faster training, but the model has less capacity to distinguish subtle patterns. Below ~64 you'd likely see noticeably worse output even on simple tasks.
- **Constraint** — must be evenly divisible by `n_heads`.

```python
n_layers: int = 6
```
How many transformer blocks are stacked on top of each other. More layers = more capacity to learn complex patterns, but more parameters and slower training.

- **Higher** — the model can learn more abstract, multi-step reasoning. Each layer refines the representation produced by the previous one. GPT-2 small has 12 layers; GPT-3 has 96.
- **Lower** — fewer parameters and faster training, but each layer has to do more work. At 1–2 layers, quality degrades significantly.

```python
n_heads: int = 6
```
Multi-head attention splits the 384-dimensional representation into 6 chunks (384/6 = 64 each), runs attention on each chunk separately, then combines them. Each head can learn to pay attention to different things.

- **Higher** — more attention "perspectives" per layer, which can help on complex tasks. But each head gets a smaller slice of `d_model`, so there are diminishing returns.
- **Lower** — fewer perspectives. At 1 head you lose the multi-head benefit entirely, though it still works.
- **Constraint** — must divide evenly into `d_model`. With `d_model=384`, valid values are 1, 2, 3, 4, 6, 8, 12, etc.

```python
ffn_hidden: int = 768
```
Inside each transformer block there's a feedforward network that expands from 384 → 768 → 384. The expansion gives the model more expressiveness per layer.

- **Higher** — more capacity within each layer. The conventional ratio is 4× `d_model` (so 1536 here), but 2× works fine at this scale.
- **Lower** — less capacity per layer. Can be compensated with more layers, but the tradeoff is usually not worth it.

```python
dropout: float = 0.1
```
During training, randomly zero out 10% of activations. This prevents the model from memorizing training data too precisely.

- **Higher** — stronger regularization, helps if the model is overfitting (training loss much lower than eval loss). Too high (e.g. 0.5) and the model can't learn effectively.
- **Lower** — less regularization. At 0.0, dropout is disabled entirely, which is fine for very small datasets or when overfitting isn't a concern. Many modern small models train without dropout.

```python
pad_id: int = 0
bos_id: int = 1   # <|im_start|>
eos_id: int = 2   # <|im_end|>
```
Special reserved token IDs. `pad_id` fills shorter sequences to match longer ones in a batch. `bos_id` marks the start of a turn, `eos_id` marks the end — the model learns to stop generating when it predicts token 2.

- These are not tunable in the normal sense — they're conventions that must match what the tokenizer was trained with. The loss function ignores positions where `y == pad_id` (see `ignore_index=0` in `model.py`).

---

## TrainConfig

```python
batch_size: int = 32
```
Process 32 training samples at once before updating weights.

- **Higher** — more stable gradient estimates (averaging over more samples), often allows a higher learning rate. Requires more GPU memory. Very large batches (1K+) can actually hurt generalization.
- **Lower** — noisier gradients, but the noise can act as a regularizer and sometimes helps the model find better solutions. Too low (e.g. 1) and training becomes very slow and unstable.

```python
learning_rate: float = 3e-4
min_lr: float = 3e-5
```
How big a step to take when updating weights. Starts at 0.0003, decays down to 0.00003 over training (cosine schedule in `train.py`).

- **Higher `learning_rate`** — learns faster early on but risks overshooting good solutions, causing loss to spike or diverge. 3e-4 is a reliable default for AdamW at this scale.
- **Lower `learning_rate`** — more cautious updates, more stable, but may need more steps to converge or get stuck in a suboptimal spot.
- **Higher `min_lr`** — the model keeps taking relatively large steps late in training, which can prevent it from settling into a sharp minimum.
- **Lower `min_lr`** — very fine-grained updates at the end of training. The 10:1 ratio (`learning_rate` / `min_lr`) used here is a common convention.

```python
weight_decay: float = 0.1
```
A regularization penalty that pushes weights toward zero, discouraging the model from relying too heavily on any single weight.

- **Higher** — stronger regularization, useful if the model is overfitting. Too high and the model is prevented from fitting the training data at all.
- **Lower** — less regularization. 0.0 disables it entirely, which can work fine for small models on small datasets.

```python
warmup_steps: int = 200
max_steps: int = 10000
```
Training runs for 10K gradient updates total. For the first 200 steps the learning rate ramps up gradually rather than starting at full speed — this prevents instability early on.

- **Higher `warmup_steps`** — more gradual ramp-up, safer for large models or high learning rates. Overkill for a 9M parameter model.
- **Lower `warmup_steps`** — jumps to full learning rate sooner. At 0 you skip warmup entirely, which sometimes causes early instability.
- **Higher `max_steps`** — more training. Whether this helps depends on whether the model has already converged. Watch the eval loss — if it stops improving, more steps won't help.
- **Lower `max_steps`** — less training, faster iteration. Useful when experimenting with architecture changes and you don't need a fully trained model to evaluate them.

```python
eval_interval: int = 200
save_interval: int = 500
```
Check validation loss every 200 steps. Save a checkpoint every 500 steps.

- These don't affect the trained model at all — only how often you get feedback and how many checkpoint files accumulate on disk.

```python
grad_clip: float = 1.0
```
If gradients get very large during backprop, scale them down so their total magnitude doesn't exceed 1.0. Prevents training from exploding.

- **Higher** — allows larger gradient steps; riskier but sometimes fine. At infinity (disabled), a single bad batch can send weights to NaN.
- **Lower** — more aggressive clipping, very safe, but if you clip too aggressively (e.g. 0.01) you slow learning significantly.
- 1.0 is a reliable default for transformers. You'd only tune this if you're seeing loss spikes or NaN.

```python
device: str = "auto"
seed: int = 42
```
`"auto"` means the training script picks CUDA → MPS → CPU in that order. `seed` makes the random number generator deterministic so you get reproducible results.

- `device` can be set to `"cuda"`, `"mps"`, or `"cpu"` explicitly if auto-detection picks the wrong one.
- Changing `seed` gives a different random initialization and data shuffle order — useful for running multiple experiments to see if results are consistent.

```python
data_dir: str = "data"
output_dir: str = "checkpoints"
```
Where to read training data from and where to write model checkpoints. These are relative to wherever you run the script from.

- Change these if you want to train on a different dataset or save checkpoints to a different location without modifying the training script itself.
