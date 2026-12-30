
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REQUIRED_FILES = ("manifest.json", "index.faiss", "metadata.jsonl")


class ArtifactError(RuntimeError):
    """Raised when the artifact bundle cannot be loaded or verified."""


@dataclass(frozen=True)
class BundleConfig:
    download_url: str
    expected_version: str
    expected_sha256: str  # lowercase hex SHA-256 of the ZIP archive
    artifacts_dir: Path = Path("artifacts")
    user_agent: str = "StudentMediaRetrieval/1.0 (grading-loader)"
    timeout_s: float = 60.0
    chunk_size: int = 1024 * 256  # 256 KB


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 256) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def _has_valid_bundle(directory: Path, expected_version: str) -> bool:
    for name in REQUIRED_FILES:
        if not (directory / name).is_file():
            return False

    manifest_path = directory / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    return str(manifest.get("bundle_version", "")).strip() == expected_version


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract ZIP while guarding against path traversal (Zip Slip)."""
    root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            target = (dest_dir / member.filename).resolve()
            if root != target and root not in target.parents:
                raise ArtifactError(f"Unsafe archive entry blocked: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def _download_stream(
    url: str,
    dest_part: Path,
    user_agent: str,
    timeout_s: float,
    chunk_size: int,
    on_progress: Callable[[int, int | None], None] | None = None,
) -> None:
    dest_part.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/octet-stream,*/*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            total_header = resp.headers.get("Content-Length")
            total_bytes = int(total_header) if total_header and total_header.isdigit() else None
            downloaded = 0

            with dest_part.open("wb") as out:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if on_progress:
                        on_progress(downloaded, total_bytes)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        dest_part.unlink(missing_ok=True)
        raise ArtifactError(f"Download failed from {url}: {exc}") from exc


def _swap_staging_into_artifacts(staging_dir: Path, artifacts_dir: Path) -> None:
    """Replace artifacts_dir contents safely using a backup swap."""
    artifacts_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(
        tempfile.mkdtemp(prefix=".backup_", dir=str(artifacts_dir.parent))
    )
    # Remove empty placeholder so rename/move works cleanly across filesystems
    backup_dir.rmdir()

    moved_existing = False
    try:
        if artifacts_dir.exists():
            os.replace(artifacts_dir, backup_dir)
            moved_existing = True
        os.replace(staging_dir, artifacts_dir)
    except OSError as exc:
        # Best-effort rollback
        if moved_existing and not artifacts_dir.exists() and backup_dir.exists():
            os.replace(backup_dir, artifacts_dir)
        raise ArtifactError(f"Failed to swap staged artifacts into place: {exc}") from exc
    finally:
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def ensure_artifacts(
    config: BundleConfig,
    force_redownload: bool = False,
    on_progress: Callable[[int, int | None], None] | None = None,
) -> Path:
    """
    Ensure `artifacts_dir` contains a valid bundle for `expected_version`.

    Order of operations:
    1. Fast path: return immediately if already valid and not forced.
    2. Download archive to `.cache/bundle.zip.part` and verify SHA-256.
    3. Extract into `.staging_<pid>`, validate required files, atomically swap.
    4. On download/network failure, fall back to any valid local bundle if present.
    """
    artifacts_dir = config.artifacts_dir
    expected_sha = config.expected_sha256.strip().lower()

    if not force_redownload and _has_valid_bundle(artifacts_dir, config.expected_version):
        return artifacts_dir

    cache_dir = artifacts_dir.parent / ".artifact_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    part_path = cache_dir / f"{config.expected_version}.zip.part"
    zip_path = cache_dir / f"{config.expected_version}.zip"

    try:
        _download_stream(
            url=config.download_url,
            dest_part=part_path,
            user_agent=config.user_agent,
            timeout_s=config.timeout_s,
            chunk_size=config.chunk_size,
            on_progress=on_progress,
        )
        os.replace(part_path, zip_path)

        actual_sha = compute_sha256(zip_path, config.chunk_size)
        if actual_sha != expected_sha:
            zip_path.unlink(missing_ok=True)
            raise ArtifactError(
                f"SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
            )

        staging_dir = Path(
            tempfile.mkdtemp(prefix=".staging_", dir=str(artifacts_dir.parent))
        )
        try:
            _safe_extract_zip(zip_path, staging_dir)
            if not _has_valid_bundle(staging_dir, config.expected_version):
                raise ArtifactError(
                    "Extracted bundle is missing required files or has mismatched bundle_version."
                )
            _swap_staging_into_artifacts(staging_dir, artifacts_dir)
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

        return artifacts_dir

    except ArtifactError as download_err:
        # Offline / firewall / rate-limit fallback: reuse valid local bundle if available
        if _has_valid_bundle(artifacts_dir, config.expected_version):
            return artifacts_dir

        raise ArtifactError(
            f"{download_err}\n"
            f"Offline fallback failed: no valid local bundle found in '{artifacts_dir}'. "
            f"Manual fix: download {config.download_url}, verify SHA-256 {expected_sha}, "
            f"and extract {REQUIRED_FILES} into '{artifacts_dir}'."
        ) from download_err