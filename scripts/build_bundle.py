from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import random
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import open_clip
import torch
from PIL import Image, UnidentifiedImageError

COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def compute_sha256(path: Path, chunk_size: int = 1024 * 256) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def count_jsonl_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype="float32")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (arr / norms).astype("float32")


def _write_faiss_index(vectors: np.ndarray, index_type: str, out_path: Path) -> faiss.Index:
    normed = _l2_normalize_rows(vectors)
    dim = int(normed.shape[1])
    if index_type == "IndexFlatIP":
        index = faiss.IndexFlatIP(dim)
    else:
        index = faiss.index_factory(dim, index_type, faiss.METRIC_INNER_PRODUCT)
        if not index.is_trained:
            index.train(normed)
    index.add(normed)
    faiss.write_index(index, str(out_path))
    return index


def _assemble_shards_to_artifacts(
    shards_dir: Path,
    out_dir: Path,
    index_type: str,
) -> tuple[int, int]:
    vec_files = sorted(shards_dir.glob("vec_*.npy"))
    meta_files = sorted(shards_dir.glob("meta_*.jsonl"))
    if not vec_files or len(vec_files) != len(meta_files):
        raise RuntimeError(f"Shard mismatch in {shards_dir}; cannot assemble artifacts.")

    all_vecs: list[np.ndarray] = []
    meta_path = out_dir / "metadata.jsonl"
    row_count = 0

    with meta_path.open("w", encoding="utf-8") as out_meta:
        for vf, mf in zip(vec_files, meta_files):
            arr = np.load(vf).astype("float32")
            lines = [ln for ln in mf.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if arr.shape[0] != len(lines):
                raise RuntimeError(f"Row mismatch between {vf.name} ({arr.shape[0]}) and {mf.name} ({len(lines)})")
            all_vecs.append(arr)
            for ln in lines:
                out_meta.write(ln + "\n")
                row_count += 1

    matrix = np.vstack(all_vecs).astype("float32")
    index = _write_faiss_index(matrix, index_type=index_type, out_path=out_dir / "index.faiss")
    if int(index.ntotal) != row_count:
        raise RuntimeError(f"Alignment failed: index.ntotal={index.ntotal} != rows={row_count}")
    return int(index.ntotal), int(matrix.shape[1])


def _fetch_commons_batch(
    category: str,
    user_agent: str,
    limit: int = 50,
    continuation: dict[str, str] | str | None = None,
    max_retries: int = 6,
) -> tuple[list[dict[str, Any]], dict[str, str] | None]:
    params: dict[str, str] = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "generator": "categorymembers",
        "gcmtitle": category,
        "gcmtype": "file",
        "gcmlimit": str(min(max(limit, 1), 50)),  # iiurlwidth caps scaled imageinfo at 50/req
        "prop": "imageinfo",
        "iiprop": "url|mime|extmetadata",
        "iiurlwidth": "480",
    }

    if isinstance(continuation, str) and continuation:
        params["gcmcontinue"] = continuation
    elif isinstance(continuation, dict):
        for k, v in continuation.items():
            if k != "continue" and v:
                params[k] = str(v)

    url = f"{COMMONS_API_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})

    data: dict[str, Any] = {}
    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=25.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            is_retryable_http = exc.code == 429 or (500 <= exc.code < 600)
            if is_retryable_http and attempt < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = (
                    float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else (2**attempt) + random.uniform(0.0, 0.5)
                )
                wait_s = min(wait_s, 30.0)
                print(f"Commons API HTTP {exc.code}; retrying in {wait_s:.1f}s ({attempt + 1}/{max_retries})")
                time.sleep(wait_s)
                continue
            raise
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            ConnectionError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
        ) as exc:
            if attempt < max_retries:
                wait_s = min((2**attempt) + random.uniform(0.0, 0.5), 30.0)
                print(f"Commons API connection error ({exc}); retrying in {wait_s:.1f}s ({attempt + 1}/{max_retries})")
                time.sleep(wait_s)
                continue
            raise

    raw_pages = data.get("query", {}).get("pages", [])
    pages = raw_pages.values() if isinstance(raw_pages, dict) else raw_pages

    items: list[dict[str, Any]] = []
    for page in pages:
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = str(info.get("mime", "")).lower()
        if mime.startswith("image/") and "svg" not in mime:
            media_type = "image"
        elif mime.startswith("video/"):
            media_type = "video"
        else:
            continue

        thumb_url = info.get("thumburl") or (info.get("url") if media_type == "image" else "")
        media_url = info.get("url", "")
        if not thumb_url and not media_url:
            continue

        ext = info.get("extmetadata") or {}
        commons_title = str(page.get("title", ""))
        items.append(
            {
                "title": commons_title.removeprefix("File:").replace("_", " "),
                "commons_title": commons_title,
                "media_type": media_type,
                "page_url": info.get("descriptionurl", ""),
                "thumb_url": thumb_url,
                "media_url": media_url,
                "license_short": (ext.get("LicenseShortName") or {}).get("value", ""),
            }
        )

    cont_obj = data.get("continue")
    next_cont = cont_obj if isinstance(cont_obj, dict) and cont_obj else None
    return items, next_cont


def _download_image(url: str, user_agent: str, max_retries: int = 2) -> Image.Image | None:
    if not url:
        return None
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                raw = resp.read()
            with Image.open(BytesIO(raw)) as im:
                return im.convert("RGB")
        except urllib.error.HTTPError as exc:
            if (exc.code == 429 or 500 <= exc.code < 600) and attempt < max_retries:
                time.sleep(min(1.0 * (2**attempt), 5.0))
                continue
            return None
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, OSError):
            if attempt < max_retries:
                time.sleep(min(1.0 * (2**attempt), 5.0))
                continue
            return None
        except UnidentifiedImageError:
            return None
    return None


def create_artifacts_from_commons(
    out_dir: Path,
    target_count: int,
    category: str,
    model_id: str,
    pretrained: str,
    index_type: str,
    shard_size: int,
    sleep_s: float,
    user_agent: str,
    continuation: dict[str, str] | None = None
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / ".shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    existing_vecs = sorted(shards_dir.glob("vec_*.npy"))
    existing_metas = sorted(shards_dir.glob("meta_*.jsonl"))
    seen_titles: set[str] = set()
    total_indexed = 0

    for mp in existing_metas:
        lines = [ln for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        total_indexed += len(lines)
        for ln in lines:
            seen_titles.add(json.loads(ln).get("commons_title", ""))

    if total_indexed < target_count:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_id, pretrained=pretrained, device=device
        )
        model.eval()

        shard_idx = len(existing_vecs)
        buf_vecs: list[np.ndarray] = []
        buf_meta: list[str] = []
        cont_file = shards_dir / "continuation.json"
        if continuation is None and existing_metas and cont_file.is_file():
            try:
                loaded_cont = json.loads(cont_file.read_text(encoding="utf-8"))
                if isinstance(loaded_cont, (dict, str)) and loaded_cont:
                    continuation = loaded_cont
            except (OSError, json.JSONDecodeError):
                pass

        while total_indexed + len(buf_vecs) < target_count:
            batch_continuation = continuation
            batch, continuation = _fetch_commons_batch(
                category=category,
                user_agent=user_agent,
                limit=50,
                continuation=continuation
            )
            if not batch:
                break

            for item in batch:
                title = item["commons_title"]
                if not title or title in seen_titles:
                    continue

                img = _download_image(item["thumb_url"] or item["media_url"], user_agent)
                if img is None:
                    continue

                tensor = preprocess(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    feat = model.encode_image(tensor).float()
                    feat = feat / feat.norm(dim=-1, keepdim=True)

                buf_vecs.append(feat.cpu().numpy().astype("float32").reshape(-1))
                buf_meta.append(json.dumps(item, ensure_ascii=False))
                seen_titles.add(title)

                if len(buf_vecs) >= shard_size or (total_indexed + len(buf_vecs) >= target_count):
                    np.save(shards_dir / f"vec_{shard_idx:04d}.npy", np.vstack(buf_vecs).astype("float32"))
                    (shards_dir / f"meta_{shard_idx:04d}.jsonl").write_text(
                        "\n".join(buf_meta) + "\n", encoding="utf-8"
                    )
                    if batch_continuation:
                        cont_file.write_text(json.dumps(batch_continuation), encoding="utf-8")
                    total_indexed += len(buf_vecs)
                    shard_idx += 1
                    buf_vecs.clear()
                    buf_meta.clear()
                    print(f"Checkpointed {total_indexed}/{target_count} items")

                if total_indexed >= target_count:
                    break
                if sleep_s > 0:
                    time.sleep(sleep_s)

            if not continuation:
                break

        if buf_vecs:
            np.save(shards_dir / f"vec_{shard_idx:04d}.npy", np.vstack(buf_vecs).astype("float32"))
            (shards_dir / f"meta_{shard_idx:04d}.jsonl").write_text(
                "\n".join(buf_meta) + "\n", encoding="utf-8"
            )
            if continuation:
                cont_file.write_text(json.dumps(continuation), encoding="utf-8")

    count, dim = _assemble_shards_to_artifacts(shards_dir=shards_dir, out_dir=out_dir, index_type=index_type)
    print(f"Artifacts ready: {count} items (dim={dim}) in {out_dir}")


def create_artifacts_from_local(
    local_dir: Path,
    out_dir: Path,
    model_id: str,
    pretrained: str,
    index_type: str,
) -> None:
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Local media directory not found: {local_dir}")

    files = sorted(
        p for p in local_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not files:
        raise ValueError(f"No supported images found in {local_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_id, pretrained=pretrained, device=device
    )
    model.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "metadata.jsonl"
    vecs: list[np.ndarray] = []

    with meta_path.open("w", encoding="utf-8") as meta_out:
        for path in files:
            try:
                with Image.open(path) as im:
                    img = im.convert("RGB")
            except (OSError, UnidentifiedImageError):
                continue

            tensor = preprocess(img).unsqueeze(0).to(device)
            with torch.no_grad():
                feat = model.encode_image(tensor).float()
                feat = feat / feat.norm(dim=-1, keepdim=True)

            vecs.append(feat.cpu().numpy().astype("float32").reshape(-1))
            row = {
                "title": path.stem,
                "commons_title": f"File:{path.name}",
                "media_type": "image",
                "page_url": "",
                "thumb_url": str(path.resolve()),
                "media_url": str(path.resolve()),
                "license_short": "local",
            }
            meta_out.write(json.dumps(row, ensure_ascii=False) + "\n")

    if not vecs:
        raise RuntimeError("Could not decode any images for indexing.")

    matrix = np.vstack(vecs).astype("float32")
    index = _write_faiss_index(matrix, index_type=index_type, out_path=out_dir / "index.faiss")
    print(f"Artifacts ready: {index.ntotal} items (dim={matrix.shape[1]}) in {out_dir}")


def build_bundle(
    source_dir: Path,
    out_zip: Path,
    version: str,
    model_id: str,
    pretrained: str,
    index_type: str = "IndexFlatIP",
) -> str:
    index_path = source_dir / "index.faiss"
    meta_path = source_dir / "metadata.jsonl"

    if not index_path.is_file():
        raise FileNotFoundError(f"Missing {index_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}")

    index = faiss.read_index(str(index_path))
    num_items = int(index.ntotal)
    meta_rows = count_jsonl_rows(meta_path)
    if meta_rows != num_items:
        raise ValueError(
            f"Row count mismatch: index.faiss has {num_items} vectors, "
            f"metadata.jsonl has {meta_rows} lines."
        )

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "bundle_version": version,
        "model_id": model_id,
        "pretrained": pretrained,
        "normalized": True,
        "index_type": index_type,
        "dimension": int(index.d),
        "num_items": num_items,
        "archive_sha256": "",
    }

    with tempfile.TemporaryDirectory() as tmp:
        manifest_tmp = Path(tmp) / "manifest.json"
        manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        draft_zip = Path(tmp) / "draft.zip"
        with zipfile.ZipFile(draft_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(index_path, arcname="index.faiss")
            zf.write(meta_path, arcname="metadata.jsonl")
            zf.write(manifest_tmp, arcname="manifest.json")

        manifest["archive_sha256"] = compute_sha256(draft_zip)
        manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(index_path, arcname="index.faiss")
            zf.write(meta_path, arcname="metadata.jsonl")
            zf.write(manifest_tmp, arcname="manifest.json")

    digest = compute_sha256(out_zip)
    (source_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CLIP+FAISS artifacts and versioned ZIP bundle.")
    parser.add_argument(
        "--mode",
        choices=["commons", "local", "bundle"],
        default="bundle",
        help="commons: fetch & embed Wikimedia Commons; local: embed local images; bundle: zip existing artifacts.",
    )
    parser.add_argument("--source-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--out-zip",
        type=Path,
        default=Path("dist/commons_clip_faiss_v1.0.0.zip"),
    )
    parser.add_argument("--version", default="v1.0.0")
    parser.add_argument("--model-id", default="ViT-B-32")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--index-type", default="IndexFlatIP")
    parser.add_argument("--skip-bundle", action="store_true", help="Only generate artifacts; do not write ZIP.")

    # Commons options
    parser.add_argument("--target-count", type=int, default=5000)
    parser.add_argument("--category", default="Category:Featured_pictures_on_Wikimedia_Commons")
    parser.add_argument("--shard-size", type=int, default=250)
    parser.add_argument("--sleep-s", type=float, default=0.15)
    parser.add_argument(
        "--user-agent",
        default="StudentMediaRetrieval/1.0 (offline-indexer; contact@example.edu)",
    )

    # Local options
    parser.add_argument("--local-dir", type=Path, default=Path("data/images"))

    args = parser.parse_args()

    if args.mode == "commons":
        create_artifacts_from_commons(
            out_dir=args.source_dir,
            target_count=args.target_count,
            category=args.category,
            model_id=args.model_id,
            pretrained=args.pretrained,
            index_type=args.index_type,
            shard_size=args.shard_size,
            sleep_s=args.sleep_s,
            user_agent=args.user_agent,
        )
    elif args.mode == "local":
        create_artifacts_from_local(
            local_dir=args.local_dir,
            out_dir=args.source_dir,
            model_id=args.model_id,
            pretrained=args.pretrained,
            index_type=args.index_type,
        )

    if args.skip_bundle:
        return

    sha256 = build_bundle(
        source_dir=args.source_dir,
        out_zip=args.out_zip,
        version=args.version,
        model_id=args.model_id,
        pretrained=args.pretrained,
        index_type=args.index_type,
    )
    print(f"Bundle written: {args.out_zip}")
    print(f"SHA-256: {sha256}")


if __name__ == "__main__":
    main()