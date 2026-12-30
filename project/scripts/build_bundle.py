from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import faiss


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

        # Write ZIP first without final hash, then re-pack once with archive_sha256 embedded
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
    # Keep a copy of the final manifest alongside source artifacts for reference
    (source_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build versioned CLIP+FAISS artifact ZIP.")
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
    args = parser.parse_args()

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