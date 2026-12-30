# Wikimedia Commons CLIP + FAISS Media Search

Interactive Streamlit interface for searching Wikimedia Commons images and videos using OpenCLIP embeddings and a local FAISS (`IndexFlatIP`) index. On first run, the app automatically downloads, verifies, and extracts a prebuilt artifact bundle—no vector database server required.

## Setup & Grading Guide

### 1. Environment & Run

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export BUNDLE_URL="[https://github.com/](https://github.com/)<owner>/<repo>/releases/download/v1.0.0/commons_clip_faiss_v1.0.0.zip"
export BUNDLE_VERSION="v1.0.0"
export BUNDLE_SHA256="<lowercase-sha256-from-build_bundle.py>"
export ARTIFACTS_DIR="artifacts"

PYTHONPATH=src streamlit run src/app.py
```

### 2. Environment Variables

| Variable | Required | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `BUNDLE_URL` | Yes | Release URL in `src/app.py` | Direct download URL for the versioned CLIP + FAISS ZIP bundle. |
| `BUNDLE_VERSION` | Yes | `v1.0.0` | Expected `bundle_version` verified against `manifest.json`. |
| `BUNDLE_SHA256` | Yes | Placeholder | Lowercase hex SHA-256 digest checked after streaming download. |
| `ARTIFACTS_DIR` | No | `artifacts` | Local directory for extracted `manifest.json`, `index.faiss`, and `metadata.jsonl`. |

### 3. Artifact Bundle Download & Verification

* **First launch:** `src/artifact_loader.py` downloads the ZIP to `artifacts/.artifact_cache/`, verifies SHA-256, extracts with path-traversal checks into a staging folder, and atomically swaps it into `ARTIFACTS_DIR`.
* **Re-verification / refresh:** Use **Re-download / Verify Bundle** in the sidebar to clear cached resources and force a fresh download.

### 4. Offline Fallback & Manual Placement

* If a download fails (no network, firewall, or rate limit) and a valid `ARTIFACTS_DIR` matching `BUNDLE_VERSION` already exists, the app reuses the local bundle automatically.
* **Manual grading fallback:** Download `BUNDLE_URL`, verify its SHA-256, and extract `manifest.json`, `index.faiss`, and `metadata.jsonl` directly into `ARTIFACTS_DIR` (at the directory root, not inside a nested subfolder).

### 5. Retrieval Core & AI Tool Disclosure

* **Retrieval core:** OpenCLIP (`ViT-B-32`, L2-normalized embeddings) + FAISS (`IndexFlatIP`) over Wikimedia Commons metadata (`metadata.jsonl`), with optional live Commons hydration/links.
* **AI tools used:** State every AI tool used during development and what it produced (e.g., architecture planning, `src/artifact_loader.py`, `src/retriever.py`, `src/app.py`, `scripts/build_bundle.py`, and README drafting), plus any human verification/edits performed. If no AI tools were used, state that explicitly here and in the report/slides.