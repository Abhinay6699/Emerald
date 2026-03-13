"""
EMERALD Backend — Flask API

Connects the EMERALD frontend to the trained GPT model.
Provides:
  POST /api/generate   — generate text from a prompt
  GET  /api/health     — health check + model info

Run locally:
  pip install flask flask-cors torch
  python app.py

For production (Render/Railway/Vercel serverless):
  See deployment/ folder.
"""

import os
import sys
import time
import logging
from pathlib import Path
from flask import Flask, request, jsonify
from flask_cors import CORS

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger("emerald")

# ── App ─────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app, origins=[
    "http://localhost:*",
    "https://*.vercel.app",
    "https://*.onrender.com",
    "https://*.railway.app",
])

# ── Model Loading ──────────────────────────────────────────────────────────
# Paths — adjust if your nanogpt/ directory is elsewhere
NANOGPT_DIR  = Path(__file__).parent.parent.parent / "nanogpt"
CKPT_PATH    = NANOGPT_DIR / "checkpoints" / "ckpt.pt"
TOK_PATH     = NANOGPT_DIR / "data" / "tokenizer.json"

model      = None
tokenizer  = None
device     = None
model_info = {}


def load_model():
    """Load the trained EMERALD model and tokenizer."""
    global model, tokenizer, device, model_info

    try:
        import torch
        sys.path.insert(0, str(NANOGPT_DIR))
        from model import GPT
        from tokenizer import BPETokenizer

        # Device selection
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

        log.info(f"Loading EMERALD on {device}...")

        if not CKPT_PATH.exists():
            log.warning(f"Checkpoint not found at {CKPT_PATH}. Running in DEMO mode.")
            model_info = {"status": "demo", "params": "no checkpoint", "device": str(device)}
            return

        # Load tokenizer
        tokenizer = BPETokenizer()
        tokenizer.load(str(TOK_PATH))

        # Load model
        ckpt = torch.load(str(CKPT_PATH), map_location=device, weights_only=False)
        cfg  = ckpt["config"]
        model = GPT(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()

        num_params = model.num_params()
        best_loss  = ckpt.get("best_val_loss", None)
        model_info = {
            "status":     "loaded",
            "params":     f"{num_params/1e6:.1f}M params",
            "val_loss":   f"{best_loss:.4f}" if best_loss else "unknown",
            "vocab_size": cfg.vocab_size,
            "context":    cfg.context_len,
            "device":     str(device),
        }
        log.info(f"EMERALD loaded — {num_params:,} params, val_loss={best_loss:.4f}")

    except ImportError as e:
        log.error(f"Import error: {e}. Make sure torch is installed.")
        model_info = {"status": "error", "error": str(e)}
    except Exception as e:
        log.error(f"Failed to load model: {e}")
        model_info = {"status": "error", "error": str(e)}


# ── Routes ──────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    """Health check — returns model status."""
    return jsonify({
        "ok":     True,
        "model":  "EMERALD",
        **model_info,
    })


@app.route("/api/generate", methods=["POST"])
def generate():
    """
    Generate text from a prompt.

    Request JSON:
      {
        "prompt":         str   — input text (required)
        "max_new_tokens": int   — tokens to generate (default: 200, max: 500)
        "temperature":    float — sampling temperature (default: 0.9)
        "top_k":          int   — top-k sampling (default: 50)
      }

    Response JSON:
      {
        "generated_text": str   — full output (prompt + generated)
        "prompt":         str   — original prompt
        "tokens_generated": int
        "time_sec":       float
      }
    """
    t0 = time.time()
    data = request.get_json(silent=True) or {}

    prompt = data.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "prompt is required"}), 400

    max_new_tokens = min(int(data.get("max_new_tokens", 200)), 500)
    temperature    = max(0.05, min(float(data.get("temperature", 0.9)), 2.0))
    top_k          = max(1, min(int(data.get("top_k", 50)), 200))

    # ── Demo mode (no model loaded) ────────────────────────────────────────
    if model is None:
        demo_text = generate_demo(prompt, max_new_tokens)
        return jsonify({
            "generated_text":   demo_text,
            "prompt":           prompt,
            "tokens_generated": max_new_tokens,
            "time_sec":         round(time.time() - t0, 3),
            "mode":             "demo",
        })

    # ── Real model inference ───────────────────────────────────────────────
    try:
        import torch

        with torch.no_grad():
            ids = tokenizer.encode(prompt)
            if len(ids) == 0:
                return jsonify({"error": "Failed to encode prompt"}), 400

            # Truncate prompt if too long
            max_ctx = model.cfg.context_len - max_new_tokens
            if len(ids) > max_ctx:
                ids = ids[-max_ctx:]

            idx = torch.tensor([ids], dtype=torch.long, device=device)
            out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)

        generated_ids  = out[0].tolist()[len(ids):]
        generated_text = prompt + tokenizer.decode(generated_ids)
        elapsed        = round(time.time() - t0, 3)

        log.info(f"Generated {len(generated_ids)} tokens in {elapsed}s "
                 f"(temp={temperature}, top_k={top_k})")

        return jsonify({
            "generated_text":   generated_text,
            "prompt":           prompt,
            "tokens_generated": len(generated_ids),
            "time_sec":         elapsed,
        })

    except Exception as e:
        log.error(f"Generation error: {e}")
        return jsonify({"error": f"Generation failed: {str(e)}"}), 500


def generate_demo(prompt: str, max_tokens: int) -> str:
    """
    Placeholder demo response when no model checkpoint is available.
    Replace with real model after training.
    """
    demo_responses = [
        " is a fascinating topic. Once EMERALD is trained on Wikipedia data, it will generate coherent and informative responses about this subject, drawing from millions of tokens of encyclopedic knowledge.",
        " — an intriguing question. After training completes, EMERALD will produce Wikipedia-style text continuations with learned grammar, facts, and structure.",
        " represents an area where EMERALD's transformer architecture will excel, having learned rich language patterns from the training corpus.",
    ]
    import hashlib
    idx = int(hashlib.md5(prompt.encode()).hexdigest(), 16) % len(demo_responses)
    return prompt + demo_responses[idx] + f" [DEMO MODE — train the model first: python nanogpt/train.py]"


# ── Startup ─────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    return jsonify({"message": "EMERALD API", "version": "1.0", "docs": "/api/health"})


if __name__ == "__main__":
    load_model()
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    log.info(f"EMERALD backend starting on port {port}...")
    app.run(host="0.0.0.0", port=port, debug=debug)
else:
    # When imported by gunicorn / vercel
    load_model()
