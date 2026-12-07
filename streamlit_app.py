#!/usr/bin/env python3
"""Streamlit entrypoint for VisionAI Pro."""

import os
import tempfile
import numpy as np
from PIL import Image
import streamlit as st

from app import (
    DEVICE,
    ModelManager,
    clip_analyze,
    detect_objects,
    ml_pipeline,
    nlp_analysis,
    nn_demo,
    process_video,
    run_multi_agent,
    segment_image,
    vision_assistant,
    vit_classify,
)


def _load_uploaded_image(uploaded_file) -> np.ndarray:
    """Read a Streamlit UploadedFile into an RGB numpy array."""
    img = Image.open(uploaded_file).convert("RGB")
    return np.array(img)


def _image_uploader(key: str):
    """Render an image uploader and return an RGB array or None."""
    uploaded = st.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg", "webp", "bmp"],
        key=key,
    )
    if uploaded is None:
        return None
    img = _load_uploaded_image(uploaded)
    st.image(img, caption="Input Image", use_container_width=True)
    return img


def main():
    st.set_page_config(
        page_title="VisionAI Pro",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("VisionAI Pro")
    st.caption(
        f"Multi-model computer vision, vision-language, and ML analysis workbench · Device: `{DEVICE.upper()}`"
    )

    with st.sidebar:
        st.subheader("Runtime & Model Cache")
        st.markdown(f"**Compute Device:** `{DEVICE}`")
        loaded = ModelManager.loaded_models()
        st.markdown(f"**Cached Models:** `{', '.join(loaded) if loaded else 'none'}`")
        if st.button("Clear Model Cache"):
            cleared = ModelManager.clear_cache()
            st.success(f"Cleared {cleared} cached model(s).")
        st.divider()
        st.caption("All models run locally — no external API keys required.")

    tab_names = [
        "Object Detection",
        "Segmentation",
        "Face & Emotion",
        "CLIP Zero-Shot",
        "ViT Classifier",
        "ML Pipeline",
        "CNN Inspector",
        "NLP & Embeddings",
        "Multi-Agent",
        "Video",
    ]
    tabs = st.tabs(tab_names)

    # 1. Object Detection
    with tabs[0]:
        st.subheader("YOLOv8 Object Detection")
        col_in, col_out = st.columns([5, 7])
        with col_in:
            img = _image_uploader("det_img")
            conf = st.slider("Confidence Threshold", 0.10, 0.90, 0.25, 0.05, key="det_conf")
            run_det = st.button("Run Detection", type="primary", key="det_btn")
        with col_out:
            if run_det:
                if img is None:
                    st.warning("Please upload an image first.")
                else:
                    with st.spinner("Running YOLOv8..."):
                        annotated, rpt = detect_objects(img, conf)
                    st.image(annotated, caption="Detections", use_container_width=True)
                    st.markdown(rpt)
            else:
                st.info("Upload an image and click Run Detection to inspect bounding boxes.")

    # 2. Segmentation
    with tabs[1]:
        st.subheader("Semantic Segmentation (Segformer)")
        col_in, col_out = st.columns([5, 7])
        with col_in:
            img = _image_uploader("seg_img")
            run_seg = st.button("Run Segmentation", type="primary", key="seg_btn")
        with col_out:
            if run_seg:
                if img is None:
                    st.warning("Please upload an image first.")
                else:
                    with st.spinner("Segmenting scene..."):
                        seg_map, overlay, rpt = segment_image(img)
                    c1, c2 = st.columns(2)
                    c1.image(seg_map, caption="Class Mask", use_container_width=True)
                    c2.image(overlay, caption="Overlay", use_container_width=True)
                    st.markdown(rpt)
            else:
                st.info("Upload an image and click Run Segmentation to view pixel coverage.")

    # 3. Face & Emotion
    with tabs[2]:
        st.subheader("Face Detection & Emotion Recognition")
        col_in, col_out = st.columns([5, 7])
        with col_in:
            img = _image_uploader("face_img")
            run_face = st.button("Analyze Faces", type="primary", key="face_btn")
        with col_out:
            if run_face:
                if img is None:
                    st.warning("Please upload an image first.")
                else:
                    with st.spinner("Detecting faces and expressions..."):
                        annotated, rpt = vision_assistant(img)
                    st.image(annotated, caption="Annotated Output", use_container_width=True)
                    st.markdown(rpt)
            else:
                st.info("Upload a portrait or group photo and click Analyze Faces.")

    # 4. CLIP Zero-Shot
    with tabs[3]:
        st.subheader("CLIP Vision-Language Alignment")
        col_in, col_out = st.columns([5, 7])
        with col_in:
            img = _image_uploader("clip_img")
            labels = st.text_input(
                "Candidate Labels (comma-separated)",
                value="cat, dog, bird, car, building, person, food, nature",
                key="clip_labels",
            )
            query_text = st.text_input(
                "Similarity Query (optional)",
                placeholder="A street scene at dusk",
                key="clip_query",
            )
            run_clip = st.button("Run CLIP Analysis", type="primary", key="clip_btn")
        with col_out:
            if run_clip:
                if img is None:
                    st.warning("Please upload an image first.")
                else:
                    with st.spinner("Running CLIP..."):
                        top, rpt, sim_rpt = clip_analyze(img, labels, query_text)
                    st.markdown(top)
                    if sim_rpt:
                        st.markdown(sim_rpt)
                    st.markdown(rpt)
            else:
                st.info("Upload an image and enter candidate labels to score.")

    # 5. ViT Classifier
    with tabs[4]:
        st.subheader("Vision Transformer (ViT) Classification")
        col_in, col_out = st.columns([5, 7])
        with col_in:
            img = _image_uploader("vit_img")
            run_vit = st.button("Classify Image", type="primary", key="vit_btn")
        with col_out:
            if run_vit:
                if img is None:
                    st.warning("Please upload an image first.")
                else:
                    with st.spinner("Classifying with ViT..."):
                        summary, rpt = vit_classify(img)
                    st.markdown(summary)
                    st.markdown(rpt)
            else:
                st.info("Upload an image to view top-5 ImageNet predictions.")

    # 6. ML Pipeline
    with tabs[5]:
        st.subheader("Traditional ML Benchmark")
        col_in, col_out = st.columns([5, 7])
        with col_in:
            img = _image_uploader("ml_img")
            run_ml = st.button("Run ML Benchmark", type="primary", key="ml_btn")
        with col_out:
            if run_ml:
                if img is None:
                    st.warning("Please upload an image first.")
                else:
                    with st.spinner("Extracting features and running 5-fold CV..."):
                        rpt = ml_pipeline(img)
                    st.markdown(rpt)
            else:
                st.info("Upload an image to run ResNet-18 feature extraction and classifier comparison.")

    # 7. CNN Inspector
    with tabs[6]:
        st.subheader("Custom CNN Architecture & Training")
        col_in, col_out = st.columns([5, 7])
        with col_in:
            img = _image_uploader("cnn_img")
            run_cnn = st.button("Inspect CNN", type="primary", key="cnn_btn")
        with col_out:
            if run_cnn:
                if img is None:
                    st.warning("Please upload an image first.")
                else:
                    with st.spinner("Running forward & backward pass..."):
                        rpt = nn_demo(img)
                    st.markdown(rpt)
            else:
                st.info("Upload an image to inspect CNN layers and backpropagation gradients.")

    # 8. NLP & Embeddings
    with tabs[7]:
        st.subheader("Tokenization, N-grams & Word Embeddings")
        col_in, col_out = st.columns([5, 7])
        with col_in:
            img = _image_uploader("nlp_img")
            desc = st.text_input(
                "Description (optional — auto-generated if blank)",
                placeholder="A busy street with cars and pedestrians",
                key="nlp_desc",
            )
            run_nlp = st.button("Analyze Text", type="primary", key="nlp_btn")
        with col_out:
            if run_nlp:
                if img is None:
                    st.warning("Please upload an image first.")
                else:
                    with st.spinner("Computing n-grams and CLIP embeddings..."):
                        rpt = nlp_analysis(img, desc)
                    st.markdown(rpt)
            else:
                st.info("Upload an image (and optional text) to analyze n-grams and embeddings.")

    # 9. Multi-Agent
    with tabs[8]:
        st.subheader("Multi-Agent Orchestration")
        col_in, col_out = st.columns([5, 7])
        with col_in:
            img = _image_uploader("agent_img")
            run_agents = st.button("Run Agent Pipeline", type="primary", key="agent_btn")
        with col_out:
            if run_agents:
                if img is None:
                    st.warning("Please upload an image first.")
                else:
                    with st.spinner("Running 4 specialized vision agents..."):
                        rpt = run_multi_agent(img)
                    st.markdown(rpt)
            else:
                st.info("Upload an image to run the 4-agent ReAct analysis pipeline.")

    # 10. Video
    with tabs[9]:
        st.subheader("Video Object Tracking")
        col_in, col_out = st.columns([5, 7])
        with col_in:
            vid_file = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"], key="vid_up")
            vid_conf = st.slider("Confidence Threshold", 0.10, 0.90, 0.30, 0.05, key="vid_conf")
            vid_sec = st.slider("Max Duration (seconds)", 5, 60, 15, 5, key="vid_sec")
            run_vid = st.button("Process Video", type="primary", key="vid_btn")
        with col_out:
            if run_vid:
                if vid_file is None:
                    st.warning("Please upload a video first.")
                else:
                    suffix = os.path.splitext(vid_file.name)[1] or ".mp4"
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_in:
                        tmp_in.write(vid_file.read())
                        in_path = tmp_in.name
                    try:
                        with st.spinner("Processing sampled video frames..."):
                            rpt, out_path = process_video(in_path, vid_conf, vid_sec)
                        if out_path and os.path.exists(out_path):
                            st.video(out_path)
                        st.markdown(rpt)
                    finally:
                        if os.path.exists(in_path):
                            os.remove(in_path)
            else:
                st.info("Upload a video clip and click Process Video to analyze sampled frames.")


if __name__ == "__main__":
    main()
