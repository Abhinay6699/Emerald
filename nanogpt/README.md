# nanoGPT — LLM from Scratch

A complete GPT language model built from scratch in PyTorch, trained on Wikipedia.

## Architecture

```
Input tokens (ids)
       │
       ▼
Token Embedding (vocab_size → n_embd)
       +
Positional Embedding (context_len → n_embd)    ← learned, not sinusoidal
       │
       ▼
┌─────────────────────────────────┐
│       Transformer Block × 6    │
│                                 │
│  x = x + Attention(LayerNorm(x))│  ← pre-norm + residual
│  x = x + MLP(LayerNorm(x))     │  ← pre-norm + residual
└─────────────────────────────────┘
       │
       ▼
LayerNorm
       │
       ▼
Linear (n_embd → vocab_size)     ← weight-tied with token embedding
       │
       ▼
Logits → CrossEntropyLoss (training) / Softmax + Sample (inference)
```

**Default model size: ~10M parameters**
| Hyperparameter | Value |
|---|---|
| Layers | 6 |
| Attention heads | 6 |
| Embedding dim | 384 |
| Context length | 256 tokens |
| Vocabulary | 8192 BPE tokens |
| MLP expansion | 4× (1536 hidden) |

## Quick Start

### 1. Install dependencies

```bash
pip install torch regex
pip install datasets   # optional, for faster Wikipedia download
```

### 2. Download and prepare Wikipedia data

```bash
python prepare_data.py
```

This will:
- Download ~2000 Wikipedia articles
- Train a BPE tokenizer (8192 vocab)
- Save encoded train/val splits as binary files

For more data (better results, slower training):
```bash
python prepare_data.py --num_articles 10000
```

### 3. Train the model

```bash
python train.py
```

**On CPU** this takes ~2-4 hours for 20,000 iterations. You'll see meaningful
learning within the first 1,000 iterations.

To do a quick sanity check that everything works:
```bash
python train.py --max_iters 200 --eval_interval 100
```

Training flags:
```bash
python train.py \
  --max_iters 20000 \      # total training steps
  --batch_size 32 \        # sequences per step
  --lr 3e-4 \              # peak learning rate
  --eval_interval 500 \    # eval on val set every N steps
  --resume                 # resume from checkpoint
```

### 4. Generate text

```bash
python generate.py --prompt "The history of"
python generate.py --prompt "Scientists discovered" --temperature 0.8 --top_k 40
python generate.py --prompt "In 1969," --max_new_tokens 300 --num_samples 5
```

## How Training Works

**Loss function:** Cross-entropy on next-token prediction.
For each position in the sequence, the model predicts the next token and is
penalized for giving low probability to the correct answer.

**Optimizer:** AdamW — Adam with decoupled weight decay.
Weight decay is applied to weight matrices but NOT to biases, LayerNorm
params, or embeddings (common best practice).

**Learning rate schedule:**
```
lr
 ▲
 │    /‾‾‾\
 │   /     \___________ (cosine decay)
 │  / (warmup)
 │ /
 └──────────────────────► step
```
Linear warmup for 500 steps → cosine decay to min_lr over remaining steps.

**Gradient clipping:** If gradient norm > 1.0, rescale all gradients.
Prevents exploding gradients, especially early in training.

## File Structure

```
nanogpt/
├── model.py          ← GPT, TransformerBlock, CausalSelfAttention, MLP
├── tokenizer.py      ← BPE tokenizer (train, encode, decode, save, load)
├── prepare_data.py   ← Wikipedia download + tokenize + split
├── train.py          ← training loop, optimizer, LR schedule, checkpointing
├── generate.py       ← load checkpoint and sample text
├── data/
│   ├── wiki_raw.txt       (raw text)
│   ├── wiki_train.bin     (encoded train tokens)
│   ├── wiki_val.bin       (encoded val tokens)
│   └── tokenizer.json     (BPE vocab + merges)
└── checkpoints/
    └── ckpt.pt            (best model checkpoint)
```

## Expected Training Progress

| Step | Train Loss | Val Loss | Quality |
|------|-----------|----------|---------|
| 0    | ~9.0      | ~9.0     | Random noise |
| 500  | ~5.0      | ~5.0     | Learns common words |
| 2000 | ~3.5      | ~3.7     | Wikipedia-like structure |
| 5000 | ~2.8      | ~3.1     | Readable sentences |
| 20000| ~2.2      | ~2.6     | Coherent paragraphs |

## Scaling Up

To train a bigger model, increase these:
```bash
python train.py \
  --n_layers 12 \
  --n_heads 12 \
  --n_embd 768 \
  --context_len 512 \
  --batch_size 16 \   # reduce if OOM
  --max_iters 100000
```
That's GPT-2 small (~117M params). Needs a GPU.
