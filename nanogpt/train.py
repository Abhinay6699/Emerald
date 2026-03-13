"""
Training Script for nanoGPT

Features:
  - AdamW optimizer with cosine learning rate schedule + warmup
  - Gradient clipping (prevents exploding gradients)
  - Periodic evaluation on validation set
  - Checkpoint save/resume
  - Live loss logging with estimated time remaining

Usage:
  python train.py                         # train with defaults
  python train.py --resume                # resume from last checkpoint
  python train.py --max_iters 5000        # quick test run
"""

import os
import sys
import math
import time
import argparse
import array

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, GPTConfig
from tokenizer import BPETokenizer


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser()
# Data
parser.add_argument("--data_dir",      type=str,   default="data")
parser.add_argument("--ckpt_dir",      type=str,   default="checkpoints")
# Model
parser.add_argument("--vocab_size",    type=int,   default=8192)
parser.add_argument("--context_len",   type=int,   default=256)
parser.add_argument("--n_layers",      type=int,   default=6)
parser.add_argument("--n_heads",       type=int,   default=6)
parser.add_argument("--n_embd",        type=int,   default=384)
parser.add_argument("--dropout",       type=float, default=0.1)
# Training
parser.add_argument("--batch_size",    type=int,   default=32)
parser.add_argument("--max_iters",     type=int,   default=20_000)
parser.add_argument("--lr",            type=float, default=3e-4)
parser.add_argument("--min_lr",        type=float, default=3e-5)
parser.add_argument("--warmup_iters",  type=int,   default=500)
parser.add_argument("--weight_decay",  type=float, default=0.1)
parser.add_argument("--grad_clip",     type=float, default=1.0)
# Eval & logging
parser.add_argument("--eval_interval", type=int,   default=500)
parser.add_argument("--eval_iters",    type=int,   default=50)
parser.add_argument("--log_interval",  type=int,   default=50)
parser.add_argument("--save_interval", type=int,   default=1000)
# Control
parser.add_argument("--resume",        action="store_true")
parser.add_argument("--seed",          type=int,   default=42)
args = parser.parse_args()

torch.manual_seed(args.seed)
os.makedirs(args.ckpt_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"Using device: {device}")
if device.type == "cpu":
    print("  (CPU training is slow but works fine — reduce max_iters or batch_size if needed)")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_tokens(split: str) -> torch.Tensor:
    filename = "wiki_train.bin" if split == "train" else "wiki_val.bin"
    path = os.path.join(args.data_dir, filename)
    arr = array.array("H")
    with open(path, "rb") as f:
        arr.fromfile(f, os.path.getsize(path) // 2)
    return torch.tensor(list(arr), dtype=torch.long)

print("Loading data...")
train_data = load_tokens("train")
val_data   = load_tokens("val")
print(f"  Train: {len(train_data):,} tokens")
print(f"  Val:   {len(val_data):,} tokens")


def get_batch(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sample a random batch of (input, target) pairs.
    Each sample: context_len consecutive tokens.
    Target is input shifted right by 1 (next-token prediction).
    """
    data = train_data if split == "train" else val_data
    # Random starting positions
    ix = torch.randint(len(data) - args.context_len, (args.batch_size,))
    x = torch.stack([data[i     : i + args.context_len    ] for i in ix])
    y = torch.stack([data[i + 1 : i + args.context_len + 1] for i in ix])
    return x.to(device), y.to(device)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

cfg = GPTConfig(
    vocab_size  = args.vocab_size,
    context_len = args.context_len,
    n_layers    = args.n_layers,
    n_heads     = args.n_heads,
    n_embd      = args.n_embd,
    dropout     = args.dropout,
)
model = GPT(cfg).to(device)


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

# Separate parameters into two groups:
#   - weight decay applied to weight matrices (helps generalization)
#   - no weight decay for biases, LayerNorm params, embeddings
decay_params     = [p for n, p in model.named_parameters() if p.dim() >= 2]
no_decay_params  = [p for n, p in model.named_parameters() if p.dim() < 2]

optimizer = torch.optim.AdamW(
    [
        {"params": decay_params,    "weight_decay": args.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ],
    lr=args.lr,
    betas=(0.9, 0.95),
    eps=1e-8,
)


# ---------------------------------------------------------------------------
# Learning rate schedule: linear warmup → cosine decay → min_lr
# ---------------------------------------------------------------------------

def get_lr(step: int) -> float:
    # Linear warmup
    if step < args.warmup_iters:
        return args.lr * step / args.warmup_iters
    # After max_iters: hold at min_lr
    if step >= args.max_iters:
        return args.min_lr
    # Cosine decay between warmup and max_iters
    progress = (step - args.warmup_iters) / (args.max_iters - args.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.min_lr + coeff * (args.lr - args.min_lr)


# ---------------------------------------------------------------------------
# Resume from checkpoint
# ---------------------------------------------------------------------------

start_iter = 0
best_val_loss = float("inf")
ckpt_path = os.path.join(args.ckpt_dir, "ckpt.pt")

if args.resume and os.path.exists(ckpt_path):
    print(f"Resuming from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    start_iter   = ckpt["iter"]
    best_val_loss = ckpt.get("best_val_loss", float("inf"))
    print(f"  Resumed at iteration {start_iter}, best val loss = {best_val_loss:.4f}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate() -> dict[str, float]:
    model.eval()
    losses = {}
    for split in ["train", "val"]:
        total = 0.0
        for _ in range(args.eval_iters):
            x, y = get_batch(split)
            _, loss = model(x, y)
            total += loss.item()
        losses[split] = total / args.eval_iters
    model.train()
    return losses


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

print(f"\nTraining for {args.max_iters:,} iterations...")
print(f"  batch_size={args.batch_size}, context_len={args.context_len}")
print(f"  tokens per iter: {args.batch_size * args.context_len:,}")
print()

model.train()
t0 = time.time()
running_loss = 0.0

for step in range(start_iter, args.max_iters):

    # --- Update learning rate ---
    lr = get_lr(step)
    for group in optimizer.param_groups:
        group["lr"] = lr

    # --- Forward + backward ---
    x, y = get_batch("train")

    _, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    # Gradient clipping: rescale gradients if their norm exceeds grad_clip
    # This prevents the "exploding gradient" problem common in deep nets
    if args.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

    optimizer.step()

    running_loss += loss.item()

    # --- Logging ---
    if step % args.log_interval == 0 and step > 0:
        elapsed = time.time() - t0
        iters_done = step - start_iter
        iters_remaining = args.max_iters - step
        time_per_iter = elapsed / max(iters_done, 1)
        eta_seconds = time_per_iter * iters_remaining
        eta_str = f"{eta_seconds/3600:.1f}h" if eta_seconds > 3600 else f"{eta_seconds/60:.1f}m"

        avg_loss = running_loss / args.log_interval
        running_loss = 0.0

        print(f"step {step:6d} | loss {avg_loss:.4f} | lr {lr:.2e} | "
              f"{time_per_iter*1000:.0f}ms/iter | ETA {eta_str}")

    # --- Evaluation & checkpoint ---
    if step % args.eval_interval == 0 and step > 0:
        losses = evaluate()
        print(f"\n{'─'*60}")
        print(f"  EVAL step {step} — train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f}")

        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]
            torch.save({
                "iter":          step,
                "model":         model.state_dict(),
                "optimizer":     optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "config":        cfg,
            }, ckpt_path)
            print(f"  ✓ New best val loss — checkpoint saved to {ckpt_path}")
        print(f"{'─'*60}\n")

    # --- Periodic save ---
    elif step % args.save_interval == 0 and step > 0:
        torch.save({
            "iter":          step,
            "model":         model.state_dict(),
            "optimizer":     optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "config":        cfg,
        }, ckpt_path)
        print(f"  [checkpoint saved at step {step}]")


print("\nTraining complete!")
print(f"Best val loss: {best_val_loss:.4f}")
print(f"Checkpoint:    {ckpt_path}")
print("Next: run  python generate.py")
