from __future__ import annotations

import json
import os
from pathlib import Path

import faiss
import open_clip
import streamlit as st
import torch
from PIL import Image, ImageOps

from artifact_loader import ArtifactError, BundleConfig, ensure_artifacts
from retriever import MediaRetriever

DEFAULT_URL = "https://github.com/<owner>/<repo>/releases/download/v1.0.0/commons_clip_faiss_v1.0.0.zip"
DEFAULT_VERSION = "v1.0.0"
DEFAULT_SHA256 = "<replace-with-lowercase-sha256>"


def get_bundle_config() -> BundleConfig:
    return BundleConfig(
        download_url=os.getenv("BUNDLE_URL", DEFAULT_URL),
        expected_version=os.getenv("BUNDLE_VERSION", DEFAULT_VERSION),
        expected_sha256=os.getenv("BUNDLE_SHA256", DEFAULT_SHA256),
        artifacts_dir=Path(os.getenv("ARTIFACTS_DIR", "artifacts")),
    )


@st.cache_resource(show_spinner="Downloading and verifying index bundle...")
def load_bundle_files(url: str, version: str, sha256: str, artifacts_dir_str: str) -> Path:
    cfg = BundleConfig(
        download_url=url,
        expected_version=version,
        expected_sha256=sha256,
        artifacts_dir=Path(artifacts_dir_str),
    )
    return ensure_artifacts(cfg)


@st.cache_resource(show_spinner="Loading CLIP model, FAISS index, and metadata...")
def build_retriever(artifacts_dir_str: str, device: str) -> MediaRetriever:
    base = Path(artifacts_dir_str)
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    index = faiss.read_index(str(base / "index.faiss"))
    metadata = [
        json.loads(line)
        for line in (base / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    model_id = manifest.get("model_id", "ViT-B-32")
    pretrained = manifest.get("pretrained", "openai")
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_id, pretrained=pretrained, device=device
    )
    tokenizer = open_clip.get_tokenizer(model_id)
    model.eval()

    return MediaRetriever(
        manifest=manifest,
        index=index,
        metadata=metadata,
        model=model,
        preprocess=preprocess,
        tokenizer=tokenizer,
        device=device,
        cache_path=base / ".commons_cache.json",
    )


def prepare_uploaded_image(uploaded_file, invert_sketch: bool) -> Image.Image:
    img = Image.open(uploaded_file).convert("RGB")
    if invert_sketch:
        # Helps black-on-white sketches sit closer to photo-trained CLIP embeddings
        img = ImageOps.invert(img)
    return ImageOps.expand(img, border=24, fill=(255, 255, 255))


def main() -> None:
    st.set_page_config(page_title="Commons CLIP + FAISS Search", layout="wide")
    st.title("Wikimedia Commons Media Search")

    cfg = get_bundle_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with st.sidebar:
        st.subheader("Artifact Bundle")
        if st.button("Re-download / Verify Bundle", use_container_width=True):
            st.session_state["force_redownload"] = True
            load_bundle_files.clear()
            build_retriever.clear()
            st.rerun()

        st.divider()
        st.subheader("Retrieval Options")
        media_type = st.selectbox("Media type", options=["all", "image", "video"], index=0)
        top_k = st.slider("Top-K results", min_value=1, max_value=24, value=8)
        hydrate_commons = st.checkbox("Hydrate live Commons URLs & license", value=False)
        image_weight = st.slider(
            "Image / sketch weight (combined query)",
            min_value=0.1,
            max_value=0.9,
            value=0.65,
            step=0.05,
        )

    force = bool(st.session_state.pop("force_redownload", False))

    try:
        if force:
            with st.spinner("Force re-downloading bundle..."):
                artifacts_dir = ensure_artifacts(cfg, force_redownload=True)
        else:
            artifacts_dir = load_bundle_files(
                cfg.download_url,
                cfg.expected_version,
                cfg.expected_sha256,
                str(cfg.artifacts_dir),
            )
    except ArtifactError as exc:
        st.error(str(exc))
        st.stop()

    retriever = build_retriever(str(artifacts_dir), device)
    st.caption(
        f"Bundle `{retriever.manifest.get('bundle_version')}` • "
        f"{retriever.index.ntotal} items • Model `{retriever.manifest.get('model_id')}` • "
        f"Device `{device}`"
    )

    col_q, col_img = st.columns([2, 1])
    with col_q:
        text_query = st.text_input(
            "Text query (optional if image/sketch uploaded)",
            placeholder="e.g., historic wooden sailboat",
        )
    with col_img:
        uploaded_file = st.file_uploader(
            "Reference image or sketch",
            type=["png", "jpg", "jpeg", "webp"],
        )
        invert_sketch = st.checkbox("Invert sketch strokes (black-on-white)", value=False)

    run_search = st.button("Search", type="primary")
    if not (run_search or text_query.strip() or uploaded_file is not None):
        return

    query_img = (
        prepare_uploaded_image(uploaded_file, invert_sketch=invert_sketch)
        if uploaded_file is not None
        else None
    )

    try:
        q_vec = retriever.encode_combined(
            text=text_query,
            image=query_img,
            image_weight=image_weight,
        )
    except ValueError as exc:
        st.warning(str(exc))
        return

    results = retriever.search(
        query_vec=q_vec,
        top_k=top_k,
        media_type=media_type,
        hydrate_commons=hydrate_commons,
    )

    if not results:
        st.info(f"No `{media_type}` items matched in the top candidates.")
        return

    grid_cols = st.columns(3)
    for i, item in enumerate(results):
        with grid_cols[i % 3]:
            if item.media_type == "video" and item.media_url:
                st.video(item.media_url)
            elif item.thumb_url:
                st.image(item.thumb_url, use_container_width=True)

            st.markdown(f"**{item.title}**")
            meta_bits = [f"Score: {item.score:.3f}", item.media_type]
            if item.license_short:
                meta_bits.append(item.license_short)
            st.caption(" • ".join(meta_bits))

            if item.page_url:
                st.link_button("Commons Page", item.page_url, use_container_width=True)


if __name__ == "__main__":
    main()