# EMERALD — Deployment Guide

Complete stack: **Emerald-green frontend → Flask API backend → EMERALD GPT model**

```
emerald/
├── frontend/
│   └── index.html          ← Standalone chat UI (no build step)
├── backend/
│   ├── app.py              ← Flask API connecting to the model
│   └── requirements.txt
└── deployment/
    ├── vercel.json         ← Vercel (frontend + serverless backend)
    ├── render.yaml         ← Render.com (recommended for GPU/large models)
    └── Dockerfile          ← Docker / Railway / Fly.io
```

---

## Option A — Run Locally (Quickest)

```bash
# 1. Train your model first (from the nanogpt/ directory)
cd nanogpt && python prepare_data.py && python train.py

# 2. Install backend deps
pip install flask flask-cors torch regex

# 3. Start the backend
cd emerald/backend
python app.py
# → Running on http://localhost:5000

# 4. Open the frontend
open emerald/frontend/index.html
# or serve it:
cd emerald/frontend && python -m http.server 3000
# → open http://localhost:3000
```

---

## Option B — Deploy to Vercel (Frontend + Serverless Backend)

> ⚠️ Vercel serverless functions have a 250MB limit — works for the 10M model.
> For larger models, use Render or Railway instead.

**Step 1:** Copy files to your project root:
```
your-project/
├── frontend/index.html
├── backend/app.py
├── backend/requirements.txt
├── nanogpt/              ← copy your nanogpt/ folder here
│   ├── model.py
│   ├── tokenizer.py
│   ├── checkpoints/ckpt.pt
│   └── data/tokenizer.json
└── vercel.json           ← from deployment/vercel.json
```

**Step 2:** Update the API URL in `frontend/index.html`:
```js
// Find this line and set your Vercel URL:
const API_BASE = 'https://your-app.vercel.app';
```

**Step 3:** Deploy:
```bash
npm i -g vercel
vercel login
vercel --prod
```

---

## Option C — Deploy to Render.com (Recommended)

Render gives you persistent storage and always-on services — better for a real model.

**Backend (Web Service):**
1. Go to [render.com](https://render.com) → New → Web Service
2. Connect your GitHub repo
3. Settings:
   - **Root Directory:** `emerald/backend`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --workers 1 --timeout 120 --bind 0.0.0.0:$PORT`
4. Add Environment Variable: `NANOGPT_DIR` = `/opt/render/project/src/nanogpt`
5. Upload your checkpoint (or train on Render using a job)

**Frontend (Static Site):**
1. New → Static Site
2. Root Directory: `emerald/frontend`
3. Publish Directory: `.`
4. Update `API_BASE` in `index.html` to your Render backend URL

---

## Option D — Docker / Railway / Fly.io

```bash
# Build
docker build -f deployment/Dockerfile -t emerald .

# Run
docker run -p 8080:8080 \
  -v $(pwd)/nanogpt/checkpoints:/app/nanogpt/checkpoints \
  -v $(pwd)/nanogpt/data:/app/nanogpt/data \
  emerald
```

**Railway:**
```bash
railway login
railway new
railway up
```

**Fly.io:**
```bash
fly launch --dockerfile deployment/Dockerfile
fly deploy
```

---

## API Reference

### `GET /api/health`
```json
{
  "ok": true,
  "model": "EMERALD",
  "status": "loaded",
  "params": "10.2M params",
  "val_loss": "2.6134",
  "vocab_size": 8192,
  "context": 256,
  "device": "cpu"
}
```

### `POST /api/generate`
```json
// Request
{
  "prompt":         "The history of artificial intelligence",
  "max_new_tokens": 200,
  "temperature":    0.9,
  "top_k":          50
}

// Response
{
  "generated_text":   "The history of artificial intelligence begins...",
  "prompt":           "The history of artificial intelligence",
  "tokens_generated": 200,
  "time_sec":         3.42
}
```

---

## Chrome Extension (Optional)

To embed EMERALD in Chrome:

1. Create `manifest.json`:
```json
{
  "manifest_version": 3,
  "name": "EMERALD",
  "version": "1.0",
  "description": "EMERALD Language Intelligence",
  "action": {
    "default_popup": "index.html",
    "default_icon": "icon.png"
  },
  "permissions": [],
  "host_permissions": ["https://your-backend.onrender.com/*"]
}
```

2. Copy `frontend/index.html` alongside `manifest.json`
3. Update `API_BASE` to your deployed backend URL
4. Chrome → `chrome://extensions` → Developer Mode → Load Unpacked → select folder

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `CORS error` | Add your frontend URL to `CORS(origins=[...])` in `app.py` |
| `Model not found` | Train first: `python nanogpt/train.py` |
| `Out of memory` | Reduce `batch_size` or use CPU |
| `Slow generation` | Expected on CPU — ~1-3 tokens/sec for 10M model |
| `Demo mode` | Backend running but no checkpoint yet — train the model |
