# inference.py

Loads a trained model and uses it to generate responses. This is the code that runs when you type `python -m guppylm chat`. It has no training logic — weights are fixed, and the model only reads forward through the network to produce output.

There are two entry points: `GuppyInference` is a reusable class you can import and call programmatically, and `main()` is the CLI wrapper that handles the interactive chat loop.

---

## `GuppyInference.__init__()`

### Loading the checkpoint

```python
ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
```

Loads the checkpoint file saved by `train.py`. `map_location=self.device` ensures the weights land on the right device — if the model was trained on a GPU but you're running inference on CPU, PyTorch will remap the tensors automatically rather than crashing. `weights_only=False` allows loading the full checkpoint dict including the embedded config.

### Config resolution

The code tries three sources for the model config, in order:

```python
# 1. config.json in the same directory as the checkpoint
if os.path.exists(config_path):
    with open(config_path) as f:
        cfg = json.load(f)
    self.config = GuppyConfig(
        vocab_size=cfg.get("vocab_size", 4096),
        max_seq_len=cfg.get("max_position_embeddings", cfg.get("max_seq_len", 128)),
        ...
    )
```

This path supports both the native key names (`max_seq_len`) and HuggingFace standard key names (`max_position_embeddings`). When the pre-trained model is downloaded from HuggingFace, its `config.json` uses HF conventions. The `.get(hf_key, .get(native_key, default))` pattern handles both without branching.

```python
# 2. Config embedded in the checkpoint dict
elif isinstance(ckpt, dict) and "config" in ckpt:
    self.config = GuppyConfig(**{k: v for k, v in ckpt["config"].items() if k in valid_fields})
```

Every checkpoint saved by `train.py` includes `"config": vars(mc)` — a plain dict of the model config at training time. This fallback handles checkpoints that don't have a `config.json` alongside them. The `if k in valid_fields` filter protects against old checkpoints that might have extra or renamed keys.

```python
# 3. Defaults
else:
    print("Warning: No config found, using defaults")
    self.config = GuppyConfig()
```

Last resort. If you somehow have a raw state dict with no config information, the defaults from `GuppyConfig` are used. This will produce wrong output if the actual model has different dimensions — the warning exists to flag this.

### Loading weights

```python
state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
self.model = GuppyLM(self.config).to(self.device)
filtered = {k: v for k, v in state_dict.items() if k in self.model.state_dict()}
self.model.load_state_dict(filtered)
self.model.eval()
```

Four things in sequence:

1. **Extract state dict** — handles both the standard checkpoint format (`{"model_state_dict": ...}`) and a raw state dict (just the weights dict directly, no wrapping).
2. **Build the model** — constructs a fresh `GuppyLM` with random weights using the resolved config.
3. **Filter keys** — only loads weights whose names exist in the model. This defensive step means a checkpoint with extra or renamed layers won't crash — mismatched keys are silently skipped. Useful when loading HuggingFace weights that might have slightly different key names.
4. **`model.eval()`** — disables dropout permanently for inference. Every call to the model will now be deterministic given the same input and sampling parameters.

---

## `_format_prompt()`

```python
def _format_prompt(self, messages):
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content") or ""
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)
```

Converts a list of `{"role": ..., "content": ...}` message dicts into the ChatML format the model was trained on. For a single user message it produces:

```
<|im_start|>user
hi guppy<|im_end|>
<|im_start|>assistant
```

Note that the assistant turn is left open — no `<|im_end|>` at the end. The model's job is to continue from that point and generate the response, which it finishes by predicting `<|im_end|>` itself.

`msg.get("content") or ""` handles `None` content gracefully — if a message has `"content": None`, the `or ""` converts it to an empty string rather than passing `None` into an f-string.

---

## `chat_completion()`

```python
def chat_completion(self, messages, temperature=0.7, max_tokens=64, top_k=50, **kwargs):
    prompt = self._format_prompt(messages)
    input_ids = self.tokenizer.encode(prompt).ids
    prompt_tokens = len(input_ids)
    input_t = torch.tensor([input_ids], dtype=torch.long, device=self.device)

    output_t, _ = self.model.generate(input_t, max_tokens, temperature, top_k)
    output_text = self.tokenizer.decode(output_t[0].tolist()[prompt_tokens:])
```

The core inference flow:

1. **Format** the messages into a ChatML prompt string
2. **Tokenize** the prompt — convert the string to a list of integer IDs
3. **Record** how many tokens the prompt used (`prompt_tokens`)
4. **Generate** — run the model's autoregressive generation loop, appending one token at a time until `<|im_end|>` or `max_tokens` is reached. The full output tensor includes the original prompt tokens followed by the newly generated tokens.
5. **Slice off the prompt** — `output_t[0].tolist()[prompt_tokens:]` extracts only the generated tokens by skipping past the input. Without this slice, decoding would return the entire prompt plus the response.
6. **Decode** — convert the generated token IDs back to a string.

```python
    if "<|im_end|>" in output_text:
        output_text = output_text.split("<|im_end|>")[0]
    if "<|im_start|>" in output_text:
        output_text = output_text.split("<|im_start|>")[0]
    resp_text = output_text.strip()
```

Two cleanup steps for when the model generates special tokens as text:

The model should stop generating when it predicts token ID 2 (`<|im_end|>`), and `generate()` in `model.py` does check for this. But the tokenizer decodes token IDs to strings, and if `<|im_end|>` somehow appears in the decoded output, this truncates at that point. It also guards against the model hallucinating into a second turn — if it starts generating `<|im_start|>` (the beginning of a new message), everything after that is cut off.

### Return format

```python
    return {
        "choices": [{
            "message": {"role": "assistant", "content": resp_text},
        }],
    }
```

The response shape mirrors the OpenAI Chat Completions API. This makes it straightforward to swap GuppyLM in or out of code that already uses the OpenAI SDK — the caller reads `result["choices"][0]["message"]["content"]` in both cases. The `**kwargs` in the method signature absorbs extra OpenAI-style parameters (like `stream`, `model`, `user`) without crashing.

---

## `main()` — the CLI

```python
if args.prompt:
    result = engine.chat_completion([{"role": "user", "content": args.prompt}])
    print(result["choices"][0]["message"]["content"])
    return
```

Single-prompt mode: pass `--prompt "your question"`, get one response, exit. Useful for scripting or quick tests without entering the interactive loop.

```python
while True:
    inp = input("\nYou> ").strip()
    if inp.lower() in ("quit", "exit", "q"):
        break
    result = engine.chat_completion([{"role": "user", "content": inp}])
    msg = result["choices"][0]["message"]
    if msg.get("content"):
        print(f"Guppy> {msg['content']}")
```

Interactive mode: reads a line of input, sends it as a fresh single-turn conversation, prints the response, repeats. Each turn is completely independent — there's no conversation history being accumulated. This is intentional: Guppy was trained on single-turn exchanges only, and the 128-token context window is too small to hold a multi-turn history without degrading quality. A fish that forgets everything is on-brand.

The `if msg.get("content")` guard skips printing if the model returns an empty response — this can happen if generation ends immediately (e.g. temperature is very low and the most likely next token is `<|im_end|>`).
