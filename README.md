# Wikimedia Commons CLIP + FAISS Media Search

Interactive Streamlit interface for searching Wikimedia Commons images and videos using OpenCLIP embeddings and a local FAISS (`IndexFlatIP`) index. On first run, the app automatically downloads, verifies, and extracts a prebuilt artifact bundle—no vector database server required.

## Project Layout

```text
project/
├── artifacts/                 # gitignored; populated by indexing or auto-download
│   ├── .shards/               # temporary resume checkpoints during indexing (delete before zipping)
│   ├── manifest.json
│   ├── index.faiss
│   └── metadata.jsonl
├── dist/                      # gitignored; output ZIP bundles from build_bundle.py
├── src/
│   ├── app.py                 # Streamlit UI (text, image/sketch, combined query, video playback)
│   ├── artifact_loader.py     # streaming download, SHA-256 verification, atomic extract, offline fallback
│   └── retriever.py           # OpenCLIP encoding, FAISS top-k, Commons hydration + disk cache
├── scripts/
│   └── build_bundle.py        # offline indexing (commons/local) + manifest/SHA-256 ZIP bundler
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup & Running

### 1. Create Environment & Install Dependencies

* **macOS / Linux (Bash / Zsh):**
  ```bash
  python -m venv .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
  ```

* **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  pip install --upgrade pip
  pip install -r requirements.txt
  ```

### 2. Offline Indexing & Bundle Creation (Terminal)

The updated `scripts/build_bundle.py` supports three modes: `commons` (fetch & embed Wikimedia Commons), `local` (embed a local folder of images), and `bundle` (package already-existing `index.faiss` and `metadata.jsonl`).

#### Option A: Index Wikimedia Commons & Build ZIP

* **macOS / Linux (Bash / Zsh):**
  ```bash
  python scripts/build_bundle.py \
    --mode commons \
    --target-count 5000 \
    --category "Category:Featured_pictures_on_Wikimedia_Commons" \
    --model-id ViT-B-32 \
    --pretrained openai \
    --index-type IndexFlatIP \
    --shard-size 250 \
    --sleep-s 0.15 \
    --source-dir artifacts \
    --out-zip dist/commons_clip_faiss_v1.0.0.zip \
    --version v1.0.0
  ```

* **Windows (PowerShell):**
  ```powershell
  python scripts/build_bundle.py `
    --mode commons `
    --target-count 5000 `
    --category "Category:Featured_pictures_on_Wikimedia_Commons" `
    --model-id ViT-B-32 `
    --pretrained openai `
    --index-type IndexFlatIP `
    --shard-size 250 `
    --sleep-s 0.15 `
    --source-dir artifacts `
    --out-zip dist/commons_clip_faiss_v1.0.0.zip `
    --version v1.0.0
  ```

#### Option B: Index Local Images Only (No ZIP Yet)

* **Bash / Zsh:**
  ```bash
  python scripts/build_bundle.py \
    --mode local \
    --local-dir data/samples \
    --source-dir artifacts \
    --skip-bundle
  ```

* **PowerShell:**
  ```powershell
  python scripts/build_bundle.py --mode local --local-dir data/samples --source-dir artifacts --skip-bundle
  ```

#### Option C: Re-Zip Existing Artifacts

* **Bash / Zsh:**
  ```bash
  python scripts/build_bundle.py \
    --mode bundle \
    --source-dir artifacts \
    --out-zip dist/commons_clip_faiss_v1.0.0.zip \
    --version v1.0.0
  ```

After bundling, copy the printed `SHA-256` value and verify the archive root contains `index.faiss`, `metadata.jsonl`, and `manifest.json` (not nested inside a subfolder). Clean up `artifacts/.shards/` before creating `<Student ID>.zip`.

### 3. Publish Bundle & Configure Environment Variables

Attach `dist/commons_clip_faiss_v1.0.0.zip` to a **public** GitHub Release tagged `v1.0.0` so unauthenticated downloads succeed (see **Offline Fallback** below if your repository must remain private).

| Variable | Required | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `BUNDLE_URL` | Yes | Release URL in `src/app.py` | Direct download URL for the versioned CLIP + FAISS ZIP bundle. |
| `BUNDLE_VERSION` | Yes | `v1.0.0` | Expected `bundle_version` verified against `manifest.json`. |
| `BUNDLE_SHA256` | Yes | Placeholder | Lowercase hex SHA-256 digest checked after streaming download. |
| `ARTIFACTS_DIR` | No | `artifacts` | Local directory for extracted `manifest.json`, `index.faiss`, and `metadata.jsonl`. |

* **macOS / Linux (Bash / Zsh):**
  ```bash
  export BUNDLE_URL="[https://github.com/](https://github.com/)<owner>/<repo>/releases/download/v1.0.0/commons_clip_faiss_v1.0.0.zip"
  export BUNDLE_VERSION="v1.0.0"
  export BUNDLE_SHA256="<lowercase-sha256>"
  export ARTIFACTS_DIR="artifacts"
  PYTHONPATH=src streamlit run src/app.py
  ```

* **Windows (PowerShell):**
  ```powershell
  $env:BUNDLE_URL="[https://github.com/](https://github.com/)<owner>/<repo>/releases/download/v1.0.0/commons_clip_faiss_v1.0.0.zip"
  $env:BUNDLE_VERSION="v1.0.0"
  $env:BUNDLE_SHA256="<lowercase-sha256>"
  $env:ARTIFACTS_DIR="artifacts"
  $env:PYTHONPATH="src"; streamlit run src/app.py
  ```

### 4. Using the App (User & Grading Walkthrough)

1. **First launch:** `src/artifact_loader.py` streams the bundle into `.artifact_cache/`, verifies SHA-256, extracts safely into `artifacts/`, and caches OpenCLIP + FAISS in memory.
2. **Search queries:** Enter a **text query**, upload a **reference image/sketch** (toggle **Invert sketch strokes** for black-on-white drawings), or combine both and adjust **Image / sketch weight**.
3. **Browse & filter:** Switch **Media type** (`all`, `image`, `video`), adjust **Top-K results**, play video items inline (or open **Commons Page** as a fallback), and optionally enable **Hydrate live Commons URLs & license**.
4. **Bundle controls:** Click **Re-download / Verify Bundle** in the sidebar to clear cached resources and re-verify the release archive.

### 5. Offline Fallback & Manual Placement

* If downloading fails (no network, firewall, or private repo auth wall) and a valid `ARTIFACTS_DIR` matching `BUNDLE_VERSION` already exists, the app reuses the local bundle automatically.
* **Manual grading fallback:** Download the ZIP bundle, verify its SHA-256, and extract `manifest.json`, `index.faiss`, and `metadata.jsonl` directly into `artifacts/` (flat at the root), then run `streamlit run src/app.py`.

### 6. CI / Automation Notes

* **What CI should run (CPU-safe):** Lint/syntax checks (`python -m compileall src scripts`), unit tests for `artifact_loader.py` (SHA-256 mismatch rejection, zip-slip blocking, atomic swap, offline fallback), and `build_bundle.py --mode bundle` against a tiny fixture `index.faiss` + `metadata.jsonl`.
* **What CI should NOT run by default:** Avoid `--mode commons` with `--target-count 5000` inside standard GitHub Actions/GitLab CI runners—Wikimedia API rate limits, network flakiness, multi-GB PyTorch/OpenCLIP downloads, and job timeouts make full indexing better suited to a local/GPU machine or a manual `workflow_dispatch` job with cached wheels.

### 7. Retrieval Core & AI Tool Disclosure

* **Retrieval core:** OpenCLIP (`ViT-B-32`, `openai`, L2-normalized embeddings) + FAISS (`IndexFlatIP`) over Wikimedia Commons metadata (`metadata.jsonl`), with optional cached Commons `imageinfo` hydration.
* **AI tools used:** Document every AI tool used during development and what it produced (e.g., architecture planning, `src/artifact_loader.py`, `src/retriever.py`, `src/app.py`, `scripts/build_bundle.py`, and `README.md`), plus any manual testing/edits. If no AI tools were used, state that explicitly here and in the report or slide deck.