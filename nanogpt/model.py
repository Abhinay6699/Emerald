"""
GPT Language Model — built from scratch in PyTorch.

Architecture: decoder-only transformer (GPT-2 style)
  - Token + learned positional embeddings
  - N x TransformerBlock (LayerNorm → MultiHeadAttention → LayerNorm → MLP)
  - Causal (masked) self-attention
  - Final LayerNorm → linear projection to vocabulary
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    vocab_size:   int   = 8192    # BPE vocabulary size
    context_len:  int   = 256     # max sequence length (context window)
    n_layers:     int   = 6       # number of transformer blocks
    n_heads:      int   = 6       # attention heads (must divide n_embd)
    n_embd:       int   = 384     # embedding dimension
    dropout:      float = 0.1     # dropout probability
    bias:         bool  = False   # use bias in Linear layers? (False = cleaner)


# ---------------------------------------------------------------------------
# Causal Self-Attention
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """
    Multi-head self-attention with a causal (lower-triangular) mask so each
    token can only attend to itself and earlier tokens — never the future.

    Steps per forward pass:
      1. Project input x into Q, K, V (all in one matrix multiply)
      2. Split into heads and reshape
      3. Compute scaled dot-product attention scores
      4. Apply causal mask (set future positions to -inf before softmax)
      5. Softmax + dropout
      6. Weighted sum of V
      7. Reassemble heads and project back to n_embd
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_heads == 0, "n_embd must be divisible by n_heads"

        self.n_heads = cfg.n_heads
        self.n_embd  = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_heads

        # Single matrix that produces Q, K, V for all heads at once (3x width)
        self.c_attn  = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        # Output projection back to n_embd
        self.c_proj  = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)

        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # Causal mask: lower-triangular matrix of ones
        # shape: (1, 1, context_len, context_len) — broadcastable over batch & heads
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(cfg.context_len, cfg.context_len))
                 .view(1, 1, cfg.context_len, cfg.context_len)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape   # batch, sequence length, embedding dim

        # 1. Compute Q, K, V all at once then split
        qkv = self.c_attn(x)                        # (B, T, 3*C)
        q, k, v = qkv.split(self.n_embd, dim=2)     # each: (B, T, C)

        # 2. Reshape into (B, n_heads, T, head_dim)
        def split_heads(t):
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        # 3. Scaled dot-product attention scores
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = (q @ k.transpose(-2, -1)) * scale    # (B, n_heads, T, T)

        # 4. Apply causal mask: positions beyond current token → -inf
        attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))

        # 5. Softmax + dropout
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        # 6. Weighted sum of values
        out = attn @ v                               # (B, n_heads, T, head_dim)

        # 7. Reassemble heads: (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.c_proj(out))


# ---------------------------------------------------------------------------
# Feed-Forward MLP
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """
    Position-wise feed-forward network applied identically to each token.
    Expands to 4x the embedding dim, applies GELU, then projects back.

    GELU (Gaussian Error Linear Unit) is used instead of ReLU — it's smoother
    and empirically works better in transformers.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc1  = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.gelu = nn.GELU()
        self.fc2  = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.gelu(self.fc1(x))))


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """
    One transformer decoder block:

      x = x + Attention(LayerNorm(x))   ← residual connection
      x = x + MLP(LayerNorm(x))         ← residual connection

    Pre-norm formulation (LayerNorm before each sub-layer) is more stable
    than the original post-norm from "Attention Is All You Need".
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1  = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2  = nn.LayerNorm(cfg.n_embd)
        self.mlp  = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# GPT Model
# ---------------------------------------------------------------------------

class GPT(nn.Module):
    """
    Full GPT language model.

    Embedding layer:
      - tok_emb: maps token ids → n_embd vectors
      - pos_emb: learned positional embedding for positions 0..context_len-1

    Body: stack of TransformerBlock

    Head: LayerNorm → Linear(n_embd, vocab_size) → logits

    Weight tying: the output projection reuses the token embedding weights.
    This halves parameters and often improves perplexity.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        self.transformer = nn.ModuleDict({
            "tok_emb":  nn.Embedding(cfg.vocab_size, cfg.n_embd),
            "pos_emb":  nn.Embedding(cfg.context_len, cfg.n_embd),
            "drop":     nn.Dropout(cfg.dropout),
            "blocks":   nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)]),
            "ln_final": nn.LayerNorm(cfg.n_embd),
        })

        # Output head — shares weights with token embedding (weight tying)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.transformer["tok_emb"].weight

        # Initialize weights
        self.apply(self._init_weights)
        # Scale residual projections by 1/sqrt(2*n_layers) per GPT-2 paper
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

        print(f"GPT initialized — {self.num_params():,} parameters")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,                  # (B, T) token ids
        targets: torch.Tensor | None = None # (B, T) next-token targets
    ):
        B, T = idx.shape
        assert T <= self.cfg.context_len, f"Sequence length {T} > context_len {self.cfg.context_len}"

        # Build input: token embeddings + positional embeddings
        positions = torch.arange(T, device=idx.device)          # (T,)
        tok = self.transformer["tok_emb"](idx)                  # (B, T, n_embd)
        pos = self.transformer["pos_emb"](positions)            # (T, n_embd)
        x = self.transformer["drop"](tok + pos)

        # Pass through transformer blocks
        for block in self.transformer["blocks"]:
            x = block(x)

        x = self.transformer["ln_final"](x)
        logits = self.lm_head(x)                                # (B, T, vocab_size)

        # Compute cross-entropy loss if targets are provided
        loss = None
        if targets is not None:
            # Flatten batch and time dims for F.cross_entropy
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),   # (B*T, vocab_size)
                targets.view(-1)                    # (B*T,)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,      # (B, T) prompt token ids
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """
        Autoregressively generate tokens one at a time.

        temperature: >1 = more random, <1 = more focused
        top_k: if set, only sample from the top-k most likely tokens
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop context to max length if needed
            idx_cond = idx[:, -self.cfg.context_len:]

            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature     # (B, vocab_size)

            if top_k is not None:
                # Zero out all logits below the top-k threshold
                topk_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < topk_vals[:, [-1]]] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)   # (B, 1)
            idx = torch.cat([idx, next_token], dim=1)

        return idx
