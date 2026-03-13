"""
Wikipedia Data Pipeline

Downloads a small slice of Wikipedia (via the Hugging Face datasets library
or a direct Wikipedia API call), cleans it, and saves:
  - data/wiki_raw.txt      (raw concatenated articles)
  - data/wiki_train.bin    (encoded token ids, uint16, for training)
  - data/wiki_val.bin      (encoded token ids, uint16, for validation)
  - data/tokenizer.json    (trained BPE tokenizer)

Usage:
  python prepare_data.py
  python prepare_data.py --num_articles 5000 --vocab_size 8192
"""

import os
import sys
import argparse
import struct
import array

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--num_articles", type=int, default=2000,
                    help="Number of Wikipedia articles to use (default: 2000)")
parser.add_argument("--vocab_size", type=int, default=8192,
                    help="BPE vocabulary size (default: 8192)")
parser.add_argument("--val_fraction", type=float, default=0.05,
                    help="Fraction of data to use for validation (default: 0.05)")
parser.add_argument("--data_dir", type=str, default="data",
                    help="Directory to save data files")
args = parser.parse_args()

os.makedirs(args.data_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Step 1: Download Wikipedia articles
# ---------------------------------------------------------------------------

def fetch_wikipedia(num_articles: int) -> str:
    """
    Fetch Wikipedia articles using the Wikipedia Action API.
    Gets full article text (not just summaries).
    """
    raw_path = os.path.join(args.data_dir, "wiki_raw.txt")

    # Check that file exists AND has content (not empty)
    if os.path.exists(raw_path) and os.path.getsize(raw_path) > 0:
        print(f"Found existing {raw_path}, skipping download.")
        with open(raw_path, encoding="utf-8") as f:
            return f.read()

    print(f"Fetching {num_articles} Wikipedia articles via API...")

    import urllib.request
    import urllib.parse
    import json
    import time as _time

    UA = "EmeraldNanoGPT/1.0 (https://github.com/emerald; contact@example.com)"

    def wiki_request(url):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())

    def get_random_titles(count):
        """Get random article titles from Wikipedia."""
        url = (f"https://en.wikipedia.org/w/api.php?"
               f"action=query&list=random&rnlimit={min(count, 20)}"
               f"&rnnamespace=0&format=json")
        data = wiki_request(url)
        return [a["title"] for a in data.get("query", {}).get("random", [])]

    def get_article_text(title):
        """Get full plaintext of a Wikipedia article."""
        url = (f"https://en.wikipedia.org/w/api.php?"
               f"action=query&titles={urllib.parse.quote(title)}"
               f"&prop=extracts&explaintext=1&format=json")
        data = wiki_request(url)
        pages = data.get("query", {}).get("pages", {})
        for pid, page in pages.items():
            return page.get("extract", "")
        return ""

    texts = []
    fetched = 0
    consecutive_failures = 0

    while fetched < num_articles and consecutive_failures < 20:
        try:
            # Get a batch of random titles
            batch_size = min(20, num_articles - fetched)
            titles = get_random_titles(batch_size)

            for title in titles:
                if fetched >= num_articles:
                    break
                try:
                    article_text = get_article_text(title)
                    if len(article_text) > 500:  # skip stubs
                        texts.append(f"=== {title} ===\n{article_text}")
                        fetched += 1
                        consecutive_failures = 0
                        if fetched % 10 == 0:
                            print(f"  {fetched}/{num_articles} articles...")
                    _time.sleep(0.05)  # be polite to the API
                except Exception:
                    consecutive_failures += 1

        except Exception:
            consecutive_failures += 1
            _time.sleep(1)

    if consecutive_failures >= 20:
        print(f"Too many failures, stopped after {fetched} articles.")

    text = "\n\n".join(texts)
    print(f"  Fetched {fetched} articles, {len(text):,} characters")

    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Raw text saved to {raw_path}")
    return text


# ---------------------------------------------------------------------------
# Step 2: Clean text
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Basic cleaning:
    - Remove lines that are just whitespace
    - Collapse 3+ newlines to 2
    - Strip leading/trailing whitespace
    """
    import re
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line for line in text.splitlines() if line.strip()]
    text = "\n".join(lines)
    return text.strip()


# ---------------------------------------------------------------------------
# Step 3: Train tokenizer
# ---------------------------------------------------------------------------

def train_tokenizer(text: str, vocab_size: int):
    tok_path = os.path.join(args.data_dir, "tokenizer.json")

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tokenizer import BPETokenizer

    tok = BPETokenizer()

    # Check that tokenizer file exists AND has actual BPE merges
    load_existing = False
    if os.path.exists(tok_path) and os.path.getsize(tok_path) > 100:
        try:
            import json
            with open(tok_path) as f:
                tok_data = json.load(f)
            if len(tok_data.get("merges", {})) > 0:
                load_existing = True
        except Exception:
            pass

    if load_existing:
        print(f"Loading existing tokenizer from {tok_path}")
        tok.load(tok_path)
    else:
        if not text:
            raise ValueError("Cannot train tokenizer: no text data available!")
        # Train on a subset (first 10M chars is plenty for BPE, but in pure Python 10M is too slow)
        # Using 100,000 chars for reasonable speed.
        train_text = text[:100_000]
        print(f"Training BPE tokenizer on {len(train_text):,} characters...")
        tok.train(train_text, vocab_size=vocab_size, verbose=True)
        tok.save(tok_path)

    return tok


# ---------------------------------------------------------------------------
# Step 4: Encode and split
# ---------------------------------------------------------------------------

def encode_and_save(text: str, tok, val_fraction: float):
    """
    Encode the full corpus, split into train/val, save as binary files.
    Each token stored as uint16 (supports vocab up to 65535).
    """
    print("Encoding corpus...")
    ids = tok.encode(text)
    print(f"  Total tokens: {len(ids):,}")

    split_idx = int(len(ids) * (1 - val_fraction))
    train_ids = ids[:split_idx]
    val_ids   = ids[split_idx:]

    print(f"  Train tokens: {len(train_ids):,}")
    print(f"  Val tokens:   {len(val_ids):,}")

    for name, data in [("wiki_train.bin", train_ids), ("wiki_val.bin", val_ids)]:
        path = os.path.join(args.data_dir, name)
        arr = array.array("H", data)   # H = unsigned short (uint16)
        with open(path, "wb") as f:
            arr.tofile(f)
        print(f"  Saved {path} ({os.path.getsize(path):,} bytes)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Wikipedia Data Pipeline")
    print("=" * 60)

    text = fetch_wikipedia(args.num_articles)
    text = clean_text(text)
    print(f"Cleaned text: {len(text):,} characters")

    tok = train_tokenizer(text, args.vocab_size)
    encode_and_save(text, tok, args.val_fraction)

    print("\nDone! Files written to:", args.data_dir)
    print("Next: run  python train.py")
