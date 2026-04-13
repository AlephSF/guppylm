# model.py

Defines the neural network. Nothing is trained or loaded here — this file just describes the architecture: how data flows through the model and what math happens at each step. The actual weights are learned during training and saved to disk as a checkpoint.

The model is a **decoder-only transformer** — the same fundamental design as GPT. It reads a sequence of tokens and predicts what token comes next at every position simultaneously. That single capability (next-token prediction) is all it does, but it's enough to generate coherent text.

Read the classes bottom-up: `Attention` → `FFN` → `Block` → `GuppyLM`.

---

## Attention

Multi-head self-attention. This is the mechanism that lets each token "look at" other tokens in the sequence and decide which ones are relevant to predicting what comes next.

```python
self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
self.out = nn.Linear(config.d_model, config.d_model)
```
Two learned weight matrices. `qkv` projects each token's vector into three separate vectors — Query, Key, and Value — all at once (hence `3 * d_model`). `out` recombines the result back to `d_model` size.

```python
def forward(self, x, mask=None):
    B, T, C = x.shape
```
`x` is a 3D tensor: `B` = batch size (how many sequences at once), `T` = sequence length (up to 128 tokens), `C` = `d_model` (384 numbers per token).

```python
    qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
```
Projects all tokens through the `qkv` matrix, then reshapes and splits the result into Q, K, V — one set per attention head. Each head operates on a `head_dim`-sized slice (384 / 6 = 64).

```python
    attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
```
The core of attention: dot-product every Query against every Key. The result is a score matrix of shape `(T, T)` — entry `[i, j]` is how much token `i` should attend to token `j`. Dividing by `sqrt(head_dim)` (√64 = 8) keeps the scores from getting too large, which would make softmax collapse to near-zero gradients.

```python
    if mask is not None:
        attn = attn.masked_fill(mask == 0, float("-inf"))
```
Applies a causal mask: sets future positions to −∞ before softmax, so they become 0 after softmax. This enforces that token `i` can only attend to tokens 0..i, not tokens that come after it. Without this, the model could "cheat" during training by looking at the answer.

```python
    attn = self.dropout(F.softmax(attn, dim=-1))
    return self.out((attn @ v).transpose(1, 2).contiguous().view(B, T, C))
```
Softmax turns the scores into probabilities (they sum to 1). Multiply those probabilities by V to get a weighted mix of value vectors — tokens that scored high contribute more. Finally, `self.out` projects the result back to `d_model` and all heads are merged back together.

---

## FFN

The feedforward network. Applied to each token independently after attention. Where attention mixes information *across* tokens, FFN processes each token *in isolation*.

```python
self.up = nn.Linear(config.d_model, config.ffn_hidden)   # 384 → 768
self.down = nn.Linear(config.ffn_hidden, config.d_model)  # 768 → 384
```
Two linear layers with a ReLU in between. The expansion to 768 and back is where most of the model's "thinking" capacity lives — it gives the model a larger space to compute in before projecting back down.

```python
def forward(self, x):
    return self.dropout(self.down(F.relu(self.up(x))))
```
Up-project → ReLU (zero out negatives) → down-project → dropout. ReLU is the only non-linearity in the entire model; without it, stacking linear layers would still just be one linear layer.

- **Why ReLU and not something fancier?** Modern models use SwiGLU or GELU, which have smoother curves and tend to train slightly better. ReLU works fine at 9M params and keeps the code simple.

---

## Block

One transformer layer. Combines attention and FFN with residual connections and layer normalization.

```python
self.norm1 = nn.LayerNorm(config.d_model)
self.attn = Attention(config)
self.norm2 = nn.LayerNorm(config.d_model)
self.ffn = FFN(config)
```
Each block has its own independent attention and FFN — their weights are not shared across layers.

```python
def forward(self, x, mask=None):
    x = x + self.attn(self.norm1(x), mask)
    x = x + self.ffn(self.norm2(x))
    return x
```
Two things happening here worth understanding:

**Pre-norm:** LayerNorm is applied *before* attention and FFN (not after). This stabilizes training — gradients flow more cleanly. Older papers applied it after; modern models apply it before.

**Residual connections:** The `x + ...` pattern adds the original input back to the output of each sub-layer. This means each layer only has to learn the *change* it wants to make to the representation, not reconstruct it from scratch. It also gives gradients a direct highway back to early layers during training, which is why deep networks became trainable at all.

---

## GuppyLM

The full model. Wires all the pieces together.

```python
self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
```
Two lookup tables. `tok_emb` converts each token ID (an integer 0–4095) into a 384-dimensional vector. `pos_emb` does the same for position (0–127). Transformers have no built-in sense of order, so position embeddings are how the model knows that token 3 comes after token 2.

- **Learned vs. fixed:** These embeddings are learned during training, not hand-designed. The model discovers for itself what representation works best.

```python
self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
self.lm_head.weight = self.tok_emb.weight  # tie weights
```
The LM head projects the final 384-dimensional representation back up to 4096 logits — one per token in the vocabulary. The highest logit is the model's prediction for the next token.

Weight tying reuses the token embedding matrix as the LM head's weight matrix. Since both layers map between the same two spaces (token IDs ↔ d_model vectors), sharing weights reduces parameters by ~1.5M and often improves quality.

```python
def forward(self, idx, targets=None):
    pos = torch.arange(T, device=idx.device)
    x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
```
Token embeddings + position embeddings, added together. This is the input to the transformer stack. Dropout is applied here once at the start.

```python
    mask = torch.tril(torch.ones(T, T, device=idx.device)).unsqueeze(0).unsqueeze(0)
    for block in self.blocks:
        x = block(x, mask)
    logits = self.lm_head(self.norm(x))
```
Build the causal mask (lower-triangular matrix of 1s), pass `x` through all 6 blocks, apply a final LayerNorm, then project to vocab logits. The output shape is `(B, T, vocab_size)` — a distribution over next tokens at every position.

```python
    if targets is not None:
        loss = F.cross_entropy(
            logits.view(-1, self.config.vocab_size),
            targets.view(-1),
            ignore_index=0,
        )
```
If training targets are provided, compute cross-entropy loss. This measures how surprised the model was by the actual next token — lower is better. `ignore_index=0` means padding positions don't contribute to the loss.

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens=64, temperature=0.7, top_k=50, **kwargs):
```
Inference-only. `@torch.no_grad()` tells PyTorch not to track gradients, which saves memory and speeds things up since we're not training.

```python
    logits = logits[:, -1, :] / temperature
```
Take only the logits for the *last* token (the next prediction), then divide by temperature.

- **Higher temperature** (e.g. 1.5) — flattens the distribution, making low-probability tokens more likely. More creative, more random, more likely to go off-topic.
- **Lower temperature** (e.g. 0.3) — sharpens the distribution toward the top token. More predictable and repetitive.
- **Temperature = 0** — always picks the single highest-probability token (greedy). Deterministic but often boring.

```python
    if top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = float("-inf")
```
Top-k sampling: keep only the 50 highest-scoring tokens and set everything else to −∞ (so they get probability 0 after softmax). This prevents the model from ever sampling a very unlikely token even at high temperature.

- **Higher top_k** — more variety, allows more surprising word choices.
- **Lower top_k** (e.g. 1) — equivalent to greedy; always picks the top token.

```python
    next_id = torch.multinomial(probs, num_samples=1)
    idx = torch.cat([idx, next_id], dim=1)
    if next_id.item() == self.config.eos_id:
        break
```
Sample one token from the probability distribution, append it to the sequence, and repeat. Stop when the model predicts `<|im_end|>` (token ID 2). This loop is why generation is slow — it runs the full forward pass once per token produced.
