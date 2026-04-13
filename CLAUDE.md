# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install dependencies
pip install torch tokenizers tqdm numpy datasets

# Full pipeline: generate data, train tokenizer, train model
python -m guppylm prepare   # generates data/ directory with train.jsonl, eval.jsonl, tokenizer.json
python -m guppylm train     # trains model, saves to checkpoints/

# Chat
python -m guppylm download  # fetch pre-trained weights from HuggingFace
python -m guppylm chat
python -m guppylm chat --prompt "tell me a joke"   # single-turn, non-interactive

# Export for browser demo (requires onnxruntime)
python tools/export_onnx.py                  # outputs docs/model.onnx (quantized uint8)
python tools/export_onnx.py --no-quantize    # keep float32
python tools/export_onnx.py --push           # also upload to HuggingFace (needs .env)

# Regenerate Colab notebooks from source
make notebook
```

There is no test suite or linter configured.

## Architecture

### Data pipeline

`generate_data.py` uses template composition with randomized vocabulary pools (30 tank objects, 17 food types, 25 activities, etc.) to produce 60K synthetic single-turn conversations across 60 fish-themed topics. Output is JSONL at `data/train.jsonl` and `data/eval.jsonl`, where each line is `{"text": "<formatted conversation>"}`.

`prepare_data.py` calls `generate_data.py`, then trains a 4096-token BPE tokenizer (HuggingFace `tokenizers` library) on the generated corpus and saves it to `data/tokenizer.json`.

### Conversation format (ChatML)

All training samples and inference prompts use:
```
<|im_start|>user
<user message><|im_end|>
<|im_start|>assistant
<response><|im_end|>
```

Special token IDs: `<pad>=0`, `<|im_start|>=1`, `<|im_end|>=2`.

### Model (`guppylm/model.py`)

Vanilla decoder-only transformer: token embeddings + learned positional embeddings → 6× `Block` (pre-norm LayerNorm → multi-head attention → pre-norm LayerNorm → ReLU FFN) → LayerNorm → LM head. Embedding weights are tied to the LM head. No RoPE, no GQA, no SwiGLU.

Config lives in `GuppyConfig` (d_model=384, 6 layers, 6 heads, ffn=768) and `TrainConfig` (both in `config.py`). These are the only knobs — change them there before training.

### Training (`guppylm/train.py`)

AdamW with cosine LR decay (warmup 200 steps, 10K total). AMP enabled on CUDA only. Saves `checkpoints/best_model.pt` (lowest eval loss), `checkpoints/step_N.pt` every 500 steps, and `checkpoints/final_model.pt`. Each checkpoint is `{"step", "model_state_dict", "config", ...}`.

### Inference (`guppylm/inference.py`)

`GuppyInference` loads a checkpoint and exposes `chat_completion(messages, ...)` following OpenAI message format. The CLI (`main()`) wraps this for interactive and single-prompt modes. Generation truncates at `<|im_end|>` to prevent the model leaking into a next turn.

Config resolution order when loading a checkpoint:
1. `config.json` in the same directory as the checkpoint (supports both HuggingFace keys and native keys)
2. `"config"` key embedded in the checkpoint dict
3. `GuppyConfig()` defaults

### Browser demo (`docs/`)

`docs/index.html` runs inference entirely in the browser via ONNX Runtime Web (WebAssembly). It loads `docs/model.onnx` (quantized uint8, ~10 MB) and `docs/tokenizer.json`. `tools/export_onnx.py` produces both files. The demo is served via GitHub Pages.

### Tools (`tools/`)

Standalone scripts that add `guppylm/` to `sys.path` and import directly (no package install required). `export_dataset.py` and `export_model.py` push to HuggingFace; they read `HF_TOKEN` and `HF_REPO` from a `.env` file in the project root.

## Annotated source docs

Each core module in `guppylm/` has a companion `.md` file written for educational purposes — aimed at readers who know basic Python but are new to ML. Each doc explains the code line by line, covers the "why" behind design decisions, and describes how changing key values affects model quality or training behaviour. Do not remove or overwrite these files.

| Doc | What it explains |
|---|---|
| `guppylm/config.md` | Every hyperparameter and the effect of raising or lowering it |
| `guppylm/model.md` | Transformer architecture, attention mechanism, generation loop |
| `guppylm/dataset.md` | Tokenization, the x/y offset, padding |
| `guppylm/generate_data.md` | Template composition, vocabulary pools, output format |
| `guppylm/prepare_data.md` | BPE tokenizer training, special tokens, why a custom tokenizer |
| `guppylm/train.md` | Training loop, LR schedule, gradient update steps, checkpointing |
| `guppylm/inference.md` | Checkpoint loading, prompt formatting, generation, stateless turns |
