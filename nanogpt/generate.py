"""
Text Generation Script

Loads a trained checkpoint and generates text from a prompt.

Usage:
  python generate.py --prompt "The history of artificial intelligence"
  python generate.py --prompt "In 1969," --max_new_tokens 300 --temperature 0.8
  python generate.py --prompt "Scientists discovered" --top_k 40
"""

import os
import sys
import argparse

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, GPTConfig
from tokenizer import BPETokenizer


parser = argparse.ArgumentParser()
parser.add_argument("--prompt",         type=str,   default="The history of")
parser.add_argument("--max_new_tokens", type=int,   default=200)
parser.add_argument("--temperature",    type=float, default=0.9,
                    help=">1 = more random, <1 = more focused (default: 0.9)")
parser.add_argument("--top_k",          type=int,   default=50,
                    help="Only sample from top-k tokens (default: 50)")
parser.add_argument("--num_samples",    type=int,   default=3,
                    help="Number of independent samples to generate")
parser.add_argument("--ckpt_dir",       type=str,   default="checkpoints")
parser.add_argument("--data_dir",       type=str,   default="data")
args = parser.parse_args()

# Device
device = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)

# Load tokenizer
tok = BPETokenizer()
tok.load(os.path.join(args.data_dir, "tokenizer.json"))

# Load model from checkpoint
ckpt_path = os.path.join(args.ckpt_dir, "ckpt.pt")
print(f"Loading checkpoint from {ckpt_path}...")
ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

cfg = ckpt["config"]
model = GPT(cfg).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

print(f"Model loaded — {model.num_params():,} params | "
      f"best val loss: {ckpt.get('best_val_loss', '?'):.4f}")
print()

# Encode prompt
prompt_ids = tok.encode(args.prompt)
idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

# Generate
print(f"Prompt: \"{args.prompt}\"")
print("=" * 60)

for i in range(args.num_samples):
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    generated_ids = out[0].tolist()[len(prompt_ids):]  # strip prompt
    text = args.prompt + tok.decode(generated_ids)

    print(f"\n[Sample {i+1}]")
    print(text)
    print("-" * 60)
