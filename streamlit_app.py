#!/usr/bin/env python3
"""Guided Streamlit interface for VisionAI Pro."""

from contextlib import contextmanager
from io import BytesIO
import os
from pathlib import Path
import tempfile

import numpy as np
import streamlit as st
from PIL import Image

from app import (
    DEVICE,
    ModelManager,
    clip_analyze,
    detect_objects,
    ml_pipeline,
    nn_demo,
    nlp_analysis,
    process_video,
    run_multi_agent,
    segment_image,
    vision_assistant,
    vit_classify,
)


TOOLS = [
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

TOOL_INFO = {
    "Object Detection": (
        "YOLOv8 Object Detection",
        "Find and label objects in an image with confidence-scored bounding boxes.",
    ),
    "Segmentation": (
        "Semantic Segmentation",
        "See which pixels belong to the objects and regions in your image.",
    ),
    "Face & Emotion": (
        "Face & Emotion Analysis",
        "Locate faces, estimate expressions, and review image scene statistics.",
    ),
    "CLIP Zero-Shot": (
        "CLIP Zero-Shot Classification",
        "Compare an image with your own labels without task-specific training.",
    ),
    "ViT Classifier": (
        "Vision Transformer Classifier",
        "Rank likely ImageNet categories for the image using a vision transformer.",
    ),
    "ML Pipeline": (
        "Traditional ML Pipeline",
        "Extract image features, reduce dimensions, and compare classic classifiers.",
    ),
    "CNN Inspector": (
        "CNN Inspector",
        "Explore a custom convolutional network and its forward and training steps.",
    ),
    "NLP & Embeddings": (
        "NLP & Embeddings",
        "Explore text tokens, n-grams, and CLIP word-vector similarities.",
    ),
    "Multi-Agent": (
        "Multi-Agent Vision Analysis",
        "Run the coordinated vision agents and inspect their combined findings.",
    ),
    "Video": (
        "Video Understanding",
        "Analyze sampled video frames and review object frequency over time.",
    ),
}


def _load_styles() -> None:
    css = Path(__file__).with_name("styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _render_header() -> None:
    st.markdown(
        f"""
        <div class="vision-header">
          <h1>VisionAI Pro</h1>
          <div class="vision-device">Device: {DEVICE.upper()}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_navigation() -> str:
    selected = st.pills(
        "Choose a tool",
        options=TOOLS,
        selection_mode="single",
        default="Object Detection",
        required=True,
        key="tool-navigation",
        wrap=True,
        width="stretch",
        label_visibility="collapsed",
    )
    return selected or "Object Detection"


def _render_tool_heading(tool: str) -> None:
    title, description = TOOL_INFO[tool]
    st.markdown(
        f"""
        <div class="vision-tool-heading">
          <h2>{title}</h2>
          <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


@contextmanager
def _step_card(column, title: str, key: str):
    with column.container(key=key):
        st.markdown(
            f'<h3 class="vision-step-title">{title}</h3>',
            unsafe_allow_html=True,
        )
        yield


def _step_columns():
    return st.columns(3, gap="medium")


def _image_uploader(key: str):
    uploaded = st.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg", "webp", "bmp"],
        key=key,
    )
    if uploaded is None:
        return None
    image = np.array(Image.open(BytesIO(uploaded.getvalue())).convert("RGB"))
    st.image(image, caption="Image preview", width="stretch")
    return image


def _store_result(key: str, action, spinner_text: str) -> None:
    try:
        with st.spinner(spinner_text):
            result = action()
    except Exception as exc:
        result = {"error": str(exc)}
    st.session_state[f"result-{key}"] = result


def _result_error(result) -> str | None:
    if isinstance(result, dict) and "error" in result:
        return str(result["error"])
    if isinstance(result, dict):
        return _result_error(result.get("report"))
    values = result if isinstance(result, (tuple, list)) else (result,)
    for value in values:
        if isinstance(value, str) and "❌" in value:
            return value
    return None


def _image_download(image: np.ndarray) -> bytes:
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def _process_video_upload(uploaded, confidence: float, max_seconds: int) -> dict:
    suffix = Path(uploaded.name).suffix or ".mp4"
    input_path = None
    output_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_input:
            temp_input.write(uploaded.getvalue())
            input_path = temp_input.name
        report, output_path = process_video(input_path, confidence, max_seconds)
        video_bytes = Path(output_path).read_bytes() if output_path and Path(output_path).is_file() else None
        return {"report": report, "video": video_bytes}
    finally:
        for path in (input_path, output_path):
            if path and os.path.exists(path):
                os.remove(path)


def _render_object_detection() -> None:
    input_col, settings_col, results_col = _step_columns()
    with _step_card(input_col, "1. Add an image", "step-input"):
        image = _image_uploader("detection-image")

    with _step_card(settings_col, "2. Set confidence", "step-settings"):
        confidence = st.slider(
            "Confidence threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.25,
            step=0.05,
            key="detection-confidence",
            help="Lower values show more boxes. Higher values keep only confident ones.",
        )
        st.caption("Lower values show more boxes. Higher values keep only confident ones.")
        run = st.button(
            "Run detection",
            type="primary",
            key="detection-run",
            disabled=image is None,
            width="stretch",
        )
    if run and image is not None:
        _store_result(
            "object-detection",
            lambda: detect_objects(image, confidence),
            "Running object detection...",
        )

    result = st.session_state.get("result-object-detection")
    with _step_card(results_col, "3. Review results", "step-results"):
        if result is None:
            st.markdown(
                '<div class="vision-empty-state">Your annotated image appears here.</div>',
                unsafe_allow_html=True,
            )
        else:
            error = _result_error(result)
            if error:
                st.error(error)
            elif isinstance(result, (tuple, list)) and len(result) == 2:
                annotated, _ = result
                st.image(annotated, caption="Annotated image", width="stretch")
                st.download_button(
                    "Download result",
                    data=_image_download(annotated),
                    file_name="visionai-detections.png",
                    mime="image/png",
                    type="primary",
                    width="stretch",
                )

    if result is not None and not _result_error(result):
        st.markdown(result[1])


def _render_segmentation() -> None:
    input_col, settings_col, results_col = _step_columns()
    with _step_card(input_col, "1. Add an image", "step-input"):
        image = _image_uploader("segmentation-image")

    with _step_card(settings_col, "2. Configure segmentation", "step-settings"):
        st.caption("Use the pretrained Segformer model to label scene regions.")
        run = st.button(
            "Run segmentation",
            type="primary",
            key="segmentation-run",
            disabled=image is None,
            width="stretch",
        )
    if run and image is not None:
        _store_result(
            "segmentation",
            lambda: segment_image(image),
            "Segmenting the scene...",
        )

    result = st.session_state.get("result-segmentation")
    with _step_card(results_col, "3. Review segments", "step-results"):
        if result is None:
            st.markdown(
                '<div class="vision-empty-state">Your segmentation map appears here.</div>',
                unsafe_allow_html=True,
            )
        else:
            error = _result_error(result)
            if error:
                st.error(error)
            elif isinstance(result, (tuple, list)) and len(result) == 3:
                seg_map, overlay, _ = result
                st.image(seg_map, caption="Class mask", width="stretch")
                st.image(overlay, caption="Overlay", width="stretch")

    if result is not None and not _result_error(result):
        st.markdown(result[2])


def _render_face_emotion() -> None:
    input_col, settings_col, results_col = _step_columns()
    with _step_card(input_col, "1. Add a portrait", "step-input"):
        image = _image_uploader("face-image")

    with _step_card(settings_col, "2. Run face analysis", "step-settings"):
        st.caption("Face locations, expression estimates, and scene statistics are computed locally.")
        run = st.button(
            "Analyze faces",
            type="primary",
            key="face-run",
            disabled=image is None,
            width="stretch",
        )
    if run and image is not None:
        _store_result(
            "face-emotion",
            lambda: vision_assistant(image),
            "Detecting faces and expressions...",
        )

    result = st.session_state.get("result-face-emotion")
    with _step_card(results_col, "3. Review analysis", "step-results"):
        if result is None:
            st.markdown(
                '<div class="vision-empty-state">Your face analysis appears here.</div>',
                unsafe_allow_html=True,
            )
        else:
            error = _result_error(result)
            if error:
                st.error(error)
            elif isinstance(result, (tuple, list)) and len(result) == 2:
                annotated, _ = result
                st.image(annotated, caption="Face analysis", width="stretch")

    if result is not None and not _result_error(result):
        st.markdown(result[1])


def _render_clip() -> None:
    input_col, settings_col, results_col = _step_columns()
    with _step_card(input_col, "1. Add an image", "step-input"):
        image = _image_uploader("clip-image")

    with _step_card(settings_col, "2. Set labels and query", "step-settings"):
        labels = st.text_input(
            "Candidate labels",
            value="cat, dog, bird, car, building, person, food, nature",
            key="clip-labels",
            help="Separate candidate categories with commas.",
        )
        query = st.text_input(
            "Similarity query (optional)",
            placeholder="A street scene at dusk",
            key="clip-query",
        )
        run = st.button(
            "Run CLIP analysis",
            type="primary",
            key="clip-run",
            disabled=image is None,
            width="stretch",
        )
    if run and image is not None:
        _store_result(
            "clip",
            lambda: clip_analyze(image, labels, query),
            "Comparing image and text...",
        )

    result = st.session_state.get("result-clip")
    with _step_card(results_col, "3. Review predictions", "step-results"):
        if result is None:
            st.markdown(
                '<div class="vision-empty-state">Your ranked labels appear here.</div>',
                unsafe_allow_html=True,
            )
        else:
            error = _result_error(result)
            if error:
                st.error(error)
            elif isinstance(result, (tuple, list)) and len(result) == 3:
                top, _, similarity = result
                st.markdown(top)
                if similarity:
                    st.markdown(similarity)

    if result is not None and not _result_error(result):
        st.markdown(result[1])


def _render_vit() -> None:
    input_col, settings_col, results_col = _step_columns()
    with _step_card(input_col, "1. Add an image", "step-input"):
        image = _image_uploader("vit-image")

    with _step_card(settings_col, "2. Run classification", "step-settings"):
        st.caption("Rank the image against the model's ImageNet categories.")
        run = st.button(
            "Classify image",
            type="primary",
            key="vit-run",
            disabled=image is None,
            width="stretch",
        )
    if run and image is not None:
        _store_result(
            "vit",
            lambda: vit_classify(image),
            "Classifying with ViT...",
        )

    result = st.session_state.get("result-vit")
    with _step_card(results_col, "3. Review classification", "step-results"):
        if result is None:
            st.markdown(
                '<div class="vision-empty-state">Your top prediction appears here.</div>',
                unsafe_allow_html=True,
            )
        else:
            error = _result_error(result)
            if error:
                st.error(error)
            elif isinstance(result, (tuple, list)) and len(result) == 2:
                st.markdown(result[0])

    if result is not None and not _result_error(result):
        st.markdown(result[1])


def _render_ml_pipeline() -> None:
    input_col, settings_col, results_col = _step_columns()
    with _step_card(input_col, "1. Add an image", "step-input"):
        image = _image_uploader("ml-image")

    with _step_card(settings_col, "2. Run the benchmark", "step-settings"):
        st.caption("Extract image features and compare the existing classifier pipeline.")
        run = st.button(
            "Run ML benchmark",
            type="primary",
            key="ml-run",
            disabled=image is None,
            width="stretch",
        )
    if run and image is not None:
        _store_result(
            "ml-pipeline",
            lambda: ml_pipeline(image),
            "Extracting features and comparing classifiers...",
        )

    result = st.session_state.get("result-ml-pipeline")
    with _step_card(results_col, "3. Review benchmark", "step-results"):
        if result is None:
            st.markdown(
                '<div class="vision-empty-state">Your classifier comparison appears here.</div>',
                unsafe_allow_html=True,
            )
        else:
            error = _result_error(result)
            if error:
                st.error(error)
            else:
                st.success("Benchmark complete. Detailed results are below.")

    if result is not None and not _result_error(result):
        st.markdown(result)


def _render_cnn_inspector() -> None:
    input_col, settings_col, results_col = _step_columns()
    with _step_card(input_col, "1. Add an image", "step-input"):
        image = _image_uploader("cnn-image")

    with _step_card(settings_col, "2. Inspect the network", "step-settings"):
        st.caption("Run the existing CNN forward pass and training demonstration.")
        run = st.button(
            "Inspect CNN",
            type="primary",
            key="cnn-run",
            disabled=image is None,
            width="stretch",
        )
    if run and image is not None:
        _store_result(
            "cnn-inspector",
            lambda: nn_demo(image),
            "Running the CNN forward and backward pass...",
        )

    result = st.session_state.get("result-cnn-inspector")
    with _step_card(results_col, "3. Review network output", "step-results"):
        if result is None:
            st.markdown(
                '<div class="vision-empty-state">Your network inspection appears here.</div>',
                unsafe_allow_html=True,
            )
        else:
            error = _result_error(result)
            if error:
                st.error(error)
            else:
                st.success("Network inspection complete. Detailed trace is below.")

    if result is not None and not _result_error(result):
        st.markdown(result)


def _render_nlp_embeddings() -> None:
    input_col, settings_col, results_col = _step_columns()
    with _step_card(input_col, "1. Add an image", "step-input"):
        image = _image_uploader("nlp-image")

    with _step_card(settings_col, "2. Add text and analyze", "step-settings"):
        description = st.text_input(
            "Description (optional)",
            placeholder="A busy street with cars and pedestrians",
            key="nlp-description",
            help="Leave blank to use the existing automatic image description.",
        )
        run = st.button(
            "Analyze text",
            type="primary",
            key="nlp-run",
            disabled=image is None,
            width="stretch",
        )
    if run and image is not None:
        _store_result(
            "nlp-embeddings",
            lambda: nlp_analysis(image, description),
            "Computing n-grams and text embeddings...",
        )

    result = st.session_state.get("result-nlp-embeddings")
    with _step_card(results_col, "3. Review text analysis", "step-results"):
        if result is None:
            st.markdown(
                '<div class="vision-empty-state">Your text analysis appears here.</div>',
                unsafe_allow_html=True,
            )
        else:
            error = _result_error(result)
            if error:
                st.error(error)
            else:
                st.success("Text analysis complete. Detailed results are below.")

    if result is not None and not _result_error(result):
        st.markdown(result)


def _render_multi_agent() -> None:
    input_col, settings_col, results_col = _step_columns()
    with _step_card(input_col, "1. Add an image", "step-input"):
        image = _image_uploader("agent-image")

    with _step_card(settings_col, "2. Run the agent team", "step-settings"):
        st.caption("Coordinate the existing detection, segmentation, CLIP, and ViT agents.")
        run = st.button(
            "Run agent pipeline",
            type="primary",
            key="agents-run",
            disabled=image is None,
            width="stretch",
        )
    if run and image is not None:
        _store_result(
            "multi-agent",
            lambda: run_multi_agent(image),
            "Running the vision agents...",
        )

    result = st.session_state.get("result-multi-agent")
    with _step_card(results_col, "3. Review agent findings", "step-results"):
        if result is None:
            st.markdown(
                '<div class="vision-empty-state">Your agent findings appear here.</div>',
                unsafe_allow_html=True,
            )
        else:
            error = _result_error(result)
            if error:
                st.error(error)
            else:
                st.success("Agent analysis complete. Full findings are below.")

    if result is not None and not _result_error(result):
        st.markdown(result)


def _render_video() -> None:
    input_col, settings_col, results_col = _step_columns()
    with _step_card(input_col, "1. Add a video", "step-input"):
        uploaded = st.file_uploader(
            "Upload a video",
            type=["mp4", "mov", "avi", "mkv"],
            key="video-upload",
        )
        if uploaded is not None:
            st.video(uploaded.getvalue())

    with _step_card(settings_col, "2. Set processing options", "step-settings"):
        confidence = st.slider(
            "Confidence threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.30,
            step=0.05,
            key="video-confidence",
        )
        max_seconds = st.slider(
            "Maximum duration (seconds)",
            min_value=5,
            max_value=60,
            value=15,
            step=5,
            key="video-duration",
        )
        run = st.button(
            "Process video",
            type="primary",
            key="video-run",
            disabled=uploaded is None,
            width="stretch",
        )
    if run and uploaded is not None:
        _store_result(
            "video",
            lambda: _process_video_upload(uploaded, confidence, max_seconds),
            "Processing sampled video frames...",
        )

    result = st.session_state.get("result-video")
    with _step_card(results_col, "3. Review video results", "step-results"):
        if result is None:
            st.markdown(
                '<div class="vision-empty-state">Your annotated video appears here.</div>',
                unsafe_allow_html=True,
            )
        else:
            error = _result_error(result)
            if error:
                st.error(error)
            elif result.get("video"):
                st.video(result["video"])
                st.download_button(
                    "Download result",
                    data=result["video"],
                    file_name="visionai-video.mp4",
                    mime="video/mp4",
                    type="primary",
                    width="stretch",
                )
            elif result.get("report"):
                st.warning(result["report"])

    if result is not None and result.get("report") and not _result_error(result):
        st.markdown(result["report"])


def main() -> None:
    st.set_page_config(
        page_title="VisionAI Pro",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _load_styles()
    _render_header()
    selected_tool = _render_navigation()
    _render_tool_heading(selected_tool)

    with st.sidebar.expander("Runtime & Model Cache"):
        st.markdown(f"**Compute device:** `{DEVICE}`")
        loaded = ModelManager.loaded_models()
        st.markdown(f"**Cached models:** `{', '.join(loaded) if loaded else 'none'}`")
        if st.button("Clear Model Cache", key="clear-model-cache"):
            cleared = ModelManager.clear_cache()
            st.success(f"Cleared {cleared} cached model(s).")
        st.caption("All models run locally — no external API keys required.")

    if selected_tool == "Object Detection":
        _render_object_detection()
    elif selected_tool == "Segmentation":
        _render_segmentation()
    elif selected_tool == "Face & Emotion":
        _render_face_emotion()
    elif selected_tool == "CLIP Zero-Shot":
        _render_clip()
    elif selected_tool == "ViT Classifier":
        _render_vit()
    elif selected_tool == "ML Pipeline":
        _render_ml_pipeline()
    elif selected_tool == "CNN Inspector":
        _render_cnn_inspector()
    elif selected_tool == "NLP & Embeddings":
        _render_nlp_embeddings()
    elif selected_tool == "Multi-Agent":
        _render_multi_agent()
    elif selected_tool == "Video":
        _render_video()


if __name__ == "__main__":
    main()
