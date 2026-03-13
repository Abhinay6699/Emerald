"""
Byte-Pair Encoding (BPE) Tokenizer — built from scratch.

BPE works by iteratively merging the most frequent pair of adjacent tokens
in the training corpus until the vocabulary reaches the target size.

Starting vocabulary: 256 raw byte values (0-255)
Each merge step: find the most common adjacent pair → create a new token for it
Result: a vocabulary of subword units that balances coverage vs. granularity

Example:
  "low lower newest" → after merges:
  ['low', 'er', 'new', 'est'] — common subwords are kept together
"""

import os
import json
import regex as re   # 'regex' package for Unicode-aware patterns (pip install regex)
from collections import defaultdict
from typing import Optional


# GPT-2's byte-level pre-tokenization pattern
# Splits on: contractions, letters, numbers, non-whitespace chars
GPT2_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""


class BPETokenizer:
    def __init__(self):
        # vocab: id → bytes
        self.vocab: dict[int, bytes] = {}
        # merges: (pair of ids) → merged id, in merge order
        self.merges: dict[tuple[int, int], int] = {}
        self._compiled_pattern = re.compile(GPT2_SPLIT_PATTERN)

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------

    def train(self, text: str, vocab_size: int, verbose: bool = True):
        """
        Train the BPE tokenizer on `text` until vocabulary reaches `vocab_size`.
        """
        assert vocab_size >= 256, "vocab_size must be at least 256 (one per byte)"
        num_merges = vocab_size - 256

        # 1. Pre-tokenize: split text into words using GPT-2 pattern
        words = re.findall(self._compiled_pattern, text)

        # 2. Encode each word as a list of byte ids (0-255)
        #    ids_list: list of lists of ints
        ids_list = [list(word.encode("utf-8")) for word in words]

        # 3. Base vocabulary: bytes 0-255
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}

        if verbose:
            print(f"Training BPE: {len(text):,} chars, {num_merges} merges, vocab target={vocab_size}")

        # 4. Merge loop
        for i in range(num_merges):
            # Count all adjacent pairs across the corpus
            pair_counts = defaultdict(int)
            for ids in ids_list:
                for pair in zip(ids, ids[1:]):
                    pair_counts[pair] += 1

            if not pair_counts:
                break

            # Find most frequent pair
            best_pair = max(pair_counts, key=pair_counts.__getitem__)
            new_id = 256 + i

            # Record the merge
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # Apply merge across all sequences
            ids_list = [self._merge(ids, best_pair, new_id) for ids in ids_list]

            if verbose and (i % 100 == 0 or i == num_merges - 1):
                merged_str = self.vocab[new_id].decode("utf-8", errors="replace")
                print(f"  merge {i+1}/{num_merges}: {best_pair} → {new_id} '{merged_str}' "
                      f"(freq={pair_counts[best_pair]})")

        print(f"Training complete. Final vocab size: {len(self.vocab)}")

    def _merge(self, ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        """Replace all occurrences of `pair` in `ids` with `new_id`."""
        out = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    # -----------------------------------------------------------------------
    # Encode / Decode
    # -----------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Convert a string into a list of token ids."""
        # Pre-tokenize
        words = re.findall(self._compiled_pattern, text)
        ids = []
        for word in words:
            # Start with byte ids
            word_ids = list(word.encode("utf-8"))
            # Apply merges in order (merges dict preserves insertion order in Python 3.7+)
            while len(word_ids) >= 2:
                # Find the highest-priority (earliest) merge applicable
                pair_counts = {pair: self.merges[pair]
                               for pair in zip(word_ids, word_ids[1:])
                               if pair in self.merges}
                if not pair_counts:
                    break
                best_pair = min(pair_counts, key=pair_counts.__getitem__)
                word_ids = self._merge(word_ids, best_pair, self.merges[best_pair])
            ids.extend(word_ids)
        return ids

    def decode(self, ids: list[int]) -> str:
        """Convert a list of token ids back to a string."""
        raw_bytes = b"".join(self.vocab.get(i, b"") for i in ids)
        return raw_bytes.decode("utf-8", errors="replace")

    # -----------------------------------------------------------------------
    # Save / Load
    # -----------------------------------------------------------------------

    def save(self, path: str):
        """Save tokenizer to a JSON file."""
        data = {
            "merges": {f"{a},{b}": c for (a, b), c in self.merges.items()},
            "vocab":  {str(k): list(v) for k, v in self.vocab.items()},
        }
        with open(path, "w") as f:
            json.dump(data, f)
        print(f"Tokenizer saved to {path}")

    def load(self, path: str):
        """Load tokenizer from a JSON file."""
        with open(path) as f:
            data = json.load(f)
        self.merges = {
            tuple(int(x) for x in k.split(",")): v
            for k, v in data["merges"].items()
        }
        self.vocab = {int(k): bytes(v) for k, v in data["vocab"].items()}
        print(f"Tokenizer loaded from {path} ({len(self.vocab)} tokens)")

    def __len__(self):
        return len(self.vocab)
