from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import open_clip
import torch
from PIL import Image

COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"


@dataclass
class SearchResult:
    rank: int
    index_id: int
    score: float
    title: str
    media_type: str
    page_url: str
    thumb_url: str
    media_url: str
    license_short: str = ""
    raw: dict[str, Any] | None = None


class CommonsCache:
    """Simple JSON disk cache for Wikimedia Commons imageinfo responses."""

    def __init__(self, cache_path: Path, ttl_s: float = 86_400.0) -> None:
        self.cache_path = cache_path
        self.ttl_s = ttl_s
        self._data: dict[str, dict[str, Any]] = {}
        if cache_path.is_file():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except (OSError, json.JSONDecodeError):
                self._data = {}

    def get(self, title: str) -> dict[str, Any] | None:
        entry = self._data.get(title)
        if not entry:
            return None
        if (time.time() - float(entry.get("ts", 0.0))) > self.ttl_s:
            return None
        return entry.get("payload")

    def set(self, title: str, payload: dict[str, Any]) -> None:
        self._data[title] = {"ts": time.time(), "payload": payload}
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._data), encoding="utf-8")
        except OSError:
            pass


class MediaRetriever:
    def __init__(
        self,
        manifest: dict[str, Any],
        index: faiss.Index,
        metadata: list[dict[str, Any]],
        model: Any,
        preprocess: Any,
        tokenizer: Any,
        device: str = "cpu",
        cache_path: Path | None = None,
        user_agent: str = "StudentMediaRetrieval/1.0 (course-demo; student@example.edu)",
    ) -> None:
        self.manifest = manifest
        self.index = index
        self.metadata = metadata
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.device = device
        self.user_agent = user_agent
        self.cache = CommonsCache(cache_path) if cache_path else None

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vec, axis=-1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return (vec / norms).astype("float32")

    def encode_text(self, text: str) -> np.ndarray:
        tokens = self.tokenizer([text.strip()]).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(tokens).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype("float32")

    def encode_image(self, image: Image.Image) -> np.ndarray:
        tensor = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_image(tensor).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype("float32")

    def encode_combined(
        self,
        text: str | None = None,
        image: Image.Image | None = None,
        image_weight: float = 0.65,
    ) -> np.ndarray:
        parts: list[tuple[np.ndarray, float]] = []
        if text and text.strip():
            parts.append((self.encode_text(text), 1.0 - image_weight if image else 1.0))
        if image is not None:
            parts.append((self.encode_image(image), image_weight if (text and text.strip()) else 1.0))
        if not parts:
            raise ValueError("Provide at least a non-empty text query or an image/sketch.")

        blended = sum(vec * weight for vec, weight in parts)
        return self._l2_normalize(np.asarray(blended, dtype="float32"))

    def _hydrate_commons_titles(self, titles: list[str], thumb_width: int = 480) -> dict[str, dict[str, Any]]:
        """Fetch live URLs & license metadata via Wikimedia Commons Action API."""
        hydrated: dict[str, dict[str, Any]] = {}
        missing: list[str] = []

        for title in titles:
            cached = self.cache.get(title) if self.cache else None
            if cached is not None:
                hydrated[title] = cached
            else:
                missing.append(title)

        if not missing:
            return hydrated

        params = {
            "action": "query",
            "format": "json",
            "titles": "|".join(missing[:50]),
            "prop": "imageinfo",
            "iiprop": "url|mime|extmetadata",
            "iiurlwidth": str(thumb_width),
        }
        url = f"{COMMONS_API_URL}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})

        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return hydrated

        pages = data.get("query", {}).get("pages", {})
        for page in pages.values():
            title = page.get("title")
            infos = page.get("imageinfo") or []
            if not title or not infos:
                continue
            info = infos[0]
            ext = info.get("extmetadata") or {}
            payload = {
                "page_url": info.get("descriptionurl", ""),
                "thumb_url": info.get("thumburl") or info.get("url", ""),
                "media_url": info.get("url", ""),
                "license_short": (ext.get("LicenseShortName") or {}).get("value", ""),
            }
            hydrated[title] = payload
            if self.cache:
                self.cache.set(title, payload)

        return hydrated

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 12,
        media_type: str = "all",
        hydrate_commons: bool = False,
        oversample: int = 3,
    ) -> list[SearchResult]:
        if self.index.ntotal == 0:
            return []

        q = self._l2_normalize(np.asarray(query_vec, dtype="float32").reshape(1, -1))
        filter_active = media_type in {"image", "video"}
        candidate_k = min(self.index.ntotal, max(top_k * oversample, top_k)) if filter_active else min(self.index.ntotal, top_k)

        scores, indices = self.index.search(q, candidate_k)
        candidates: list[tuple[int, float, dict[str, Any]]] = []

        for idx, score in zip(indices[0], scores[0]):
            i = int(idx)
            if i < 0 or i >= len(self.metadata):
                continue
            row = self.metadata[i]
            row_type = str(row.get("media_type", "image")).lower()
            if filter_active and row_type != media_type:
                continue
            candidates.append((i, float(score), row))
            if len(candidates) >= top_k:
                break

        hydrated_map: dict[str, dict[str, Any]] = {}
        if hydrate_commons and candidates:
            titles = [
                str(row["commons_title"])
                for _, _, row in candidates
                if row.get("commons_title")
            ]
            if titles:
                hydrated_map = self._hydrate_commons_titles(titles)

        results: list[SearchResult] = []
        for rank, (i, score, row) in enumerate(candidates, start=1):
            commons_title = str(row.get("commons_title", ""))
            live = hydrated_map.get(commons_title, {})
            media_type_val = str(row.get("media_type", "image")).lower()
            media_url = live.get("media_url") or str(row.get("media_url") or row.get("thumb_url") or "")
            thumb_url = live.get("thumb_url") or str(row.get("thumb_url") or (media_url if media_type_val == "image" else ""))

            results.append(
                SearchResult(
                    rank=rank,
                    index_id=i,
                    score=score,
                    title=str(row.get("title") or commons_title or f"Item {i}"),
                    media_type=media_type_val,
                    page_url=live.get("page_url") or str(row.get("page_url") or ""),
                    thumb_url=thumb_url,
                    media_url=media_url,
                    license_short=live.get("license_short") or str(row.get("license_short", "")),
                    raw=row,
                )
            )
        return results