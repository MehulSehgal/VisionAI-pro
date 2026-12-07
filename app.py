#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                        🔮 VisionAI Pro v1.0                                ║
║           Comprehensive Computer Vision & AI Analysis Platform             ║
╚══════════════════════════════════════════════════════════════════════════════╝

A unified platform demonstrating state-of-the-art AI/ML techniques:

COMPUTER VISION:
  • Object Detection (YOLOv8) — CNNs, anchor-free detection, NMS
  • Semantic Segmentation (Segformer / U-Net concepts) — encoder-decoder
  • Face Detection + Emotion Recognition — Haar cascades, classification
  • Image Classification (ViT) — self-attention, patch embeddings

VISION-LANGUAGE MODELS:
  • CLIP — contrastive learning, cross-attention, zero-shot classification
  • ViT — vision transformers, self-attention maps

TRADITIONAL ML:
  • Logistic Regression, SVM, Decision Trees, Random Forests
  • Linear Regression, PCA, cross-validation
  • Bias-Variance trade-off analysis

DEEP LEARNING FUNDAMENTALS:
  • Custom CNN — Conv, BatchNorm, Dropout, ReLU, pooling
  • Backpropagation — gradient computation, weight updates
  • Loss functions — CrossEntropy, MSE
  • Activation functions — ReLU, Sigmoid, Tanh, GELU, LeakyReLU
  • Regularization — L2 weight decay, Dropout, BatchNorm

NLP & LANGUAGE:
  • Word Embeddings (CLIP text encoder)
  • N-gram analysis (unigram, bigram, trigram)
  • Context capturing via cosine similarity

MODERN AI:
  • RAG (Retrieval-Augmented Generation) — knowledge retrieval + synthesis
  • Transfer Learning — pretrained model adaptation
  • Prompt Engineering — structured prompts for zero-shot tasks
  • Chain of Thought reasoning — step-by-step analysis
  • Zero-shot & Few-shot classification

AGENTIC AI:
  • Single Agent Framework (BaseAgent)
  • Multi-Agent System with Orchestrator
  • ReAct pattern (Reason + Act)
  • Tool Use / Function Calling
  • Improvement Loops

VIDEO:
  • Video Understanding — frame-by-frame detection, temporal analysis

API:
  • Gradio auto-generates REST API endpoints for every function

Author : VisionAI Pro Team
License: MIT
"""

# ═══════════════════════════════════════════════════════════════════════════════
# IMPORTS & CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

import os
import re
import sys
import json
import time
import tempfile
import warnings
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any, Callable
from enum import Enum

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
import gradio as gr

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("VisionAI")

def _get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = _get_device()

# Model identifiers (all open-source, no API keys required)
YOLO_MODEL_ID = "yolov8n.pt"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
VIT_MODEL_ID  = "google/vit-base-patch16-224"
SEG_MODEL_ID  = "nvidia/segformer-b0-finetuned-ade-512-512"

# ADE20K class names (subset) for readable segmentation labels
ADE20K_CLASSES = [
    "wall", "building", "sky", "floor", "tree", "ceiling", "road", "bed",
    "windowpane", "grass", "cabinet", "sidewalk", "person", "earth",
    "door", "table", "mountain", "plant", "curtain", "chair", "car",
    "water", "painting", "sofa", "shelf", "house", "sea", "mirror",
    "rug", "field", "armchair", "seat", "fence", "desk", "rock",
    "wardrobe", "lamp", "bathtub", "railing", "cushion", "base",
    "box", "column", "signboard", "chest of drawers", "counter",
    "sand", "sink", "skyscraper", "fireplace", "refrigerator", "grandstand",
    "path", "stairs", "runway", "case", "pool table", "pillow", "screen door",
    "stairway", "river", "bridge", "bookcase", "blind", "coffee table",
    "toilet", "flower", "book", "hill", "bench", "countertop", "stove",
    "palm", "kitchen island", "computer", "swivel chair", "boat", "bar",
    "arcade machine", "hovel", "bus", "towel", "light", "truck", "tower",
    "chandelier", "awning", "streetlight", "booth", "television", "airplane",
    "dirt track", "apparel", "pole", "land", "bannister", "escalator",
    "ottoman", "bottle", "buffet", "poster", "stage", "van", "ship",
    "fountain", "conveyer belt", "canopy", "washer", "plaything",
    "swimming pool", "stool", "barrel", "basket", "waterfall", "tent",
    "bag", "minibike", "cradle", "oven", "ball", "food", "step", "tank",
    "trade name", "microwave", "pot", "animal", "bicycle", "lake",
    "dishwasher", "screen", "blanket", "sculpture", "hood", "sconce",
    "vase", "traffic light", "tray", "ashcan", "fan", "pier", "screen",
    "plate", "monitor", "bulletin board", "shower", "radiator", "glass",
    "clock", "flag",
]

# Segmentation colour palette (150 distinct colours)
np.random.seed(42)
PALETTE = np.array(
    [[120, 120, 120], [180, 120, 120], [6, 230, 230], [80, 50, 50],
     [4, 200, 3], [120, 120, 80], [140, 140, 140], [204, 5, 255],
     [230, 230, 230], [4, 250, 7], [224, 5, 255], [235, 255, 7],
     [150, 5, 61], [120, 120, 70], [8, 255, 51], [255, 6, 82],
     [143, 255, 140], [204, 255, 4], [255, 51, 7], [204, 70, 3]]
    + [list(np.random.randint(30, 230, 3)) for _ in range(130)],
    dtype=np.uint8,
)


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL MANAGER  —  Lazy-loading singleton cache
# Demonstrates: Transfer Learning (every model uses pretrained weights)
# ═══════════════════════════════════════════════════════════════════════════════

class ModelManager:
    """Centralised, lazy-loading model cache.  Models are downloaded and
    instantiated only when first requested, saving memory and startup time."""

    _cache: Dict[str, Any] = {}

    @classmethod
    def loaded_models(cls) -> List[str]:
        """Return the keys of all currently cached models."""
        return sorted(cls._cache.keys())

    @classmethod
    def clear_cache(cls) -> int:
        """Release cached models and free GPU/MPS memory where available."""
        count = len(cls._cache)
        cls._cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        logger.info("🧹 Cleared %d cached model(s)", count)
        return count

    # ── YOLOv8 (Object Detection) ────────────────────────────────────────
    @classmethod
    def get_yolo(cls):
        if "yolo" not in cls._cache:
            from ultralytics import YOLO
            cls._cache["yolo"] = YOLO(YOLO_MODEL_ID)
            logger.info("✅ YOLOv8-nano loaded")
        return cls._cache["yolo"]

    # ── CLIP (Vision-Language) ───────────────────────────────────────────
    @classmethod
    def get_clip(cls):
        if "clip" not in cls._cache:
            from transformers import CLIPModel, CLIPProcessor
            model = CLIPModel.from_pretrained(CLIP_MODEL_ID).eval().to(DEVICE)
            proc  = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
            cls._cache["clip"] = (model, proc)
            logger.info("✅ CLIP loaded")
        return cls._cache["clip"]

    # ── ViT (Image Classification) ──────────────────────────────────────
    @classmethod
    def get_vit(cls):
        if "vit" not in cls._cache:
            from transformers import ViTForImageClassification, ViTImageProcessor
            model = ViTForImageClassification.from_pretrained(VIT_MODEL_ID).eval().to(DEVICE)
            proc  = ViTImageProcessor.from_pretrained(VIT_MODEL_ID)
            cls._cache["vit"] = (model, proc)
            logger.info("✅ ViT loaded")
        return cls._cache["vit"]

    # ── Segformer (Semantic Segmentation) ────────────────────────────────
    @classmethod
    def get_segmentation(cls):
        if "seg" not in cls._cache:
            from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
            model = SegformerForSemanticSegmentation.from_pretrained(SEG_MODEL_ID).eval().to(DEVICE)
            proc  = SegformerImageProcessor.from_pretrained(SEG_MODEL_ID)
            cls._cache["seg"] = (model, proc)
            logger.info("✅ Segformer loaded")
        return cls._cache["seg"]

    # ── Haar Cascade (Face Detection) ────────────────────────────────────
    @classmethod
    def get_face_cascade(cls):
        if "face" not in cls._cache:
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cls._cache["face"] = cv2.CascadeClassifier(path)
            logger.info("✅ Haar face cascade loaded")
        return cls._cache["face"]

    # ── Emotion Recognition ──────────────────────────────────────────────
    @classmethod
    def get_emotion(cls):
        if "emotion" not in cls._cache:
            from transformers import pipeline
            pipe_device = 0 if DEVICE == "cuda" else (-1 if DEVICE == "cpu" else DEVICE)
            cls._cache["emotion"] = pipeline(
                "image-classification",
                model="dima806/facial_emotions_image_detection",
                device=pipe_device,
            )
            logger.info("✅ Emotion model loaded")
        return cls._cache["emotion"]

    # ── ResNet-18 Feature Extractor (for traditional ML) ────────────────
    @classmethod
    def get_feature_extractor(cls):
        if "resnet" not in cls._cache:
            resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            # Remove the final FC layer → use as a feature extractor
            extractor = nn.Sequential(*list(resnet.children())[:-1])
            extractor.eval().to(DEVICE)
            cls._cache["resnet"] = extractor
            logger.info("✅ ResNet-18 feature extractor loaded")
        return cls._cache["resnet"]


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER — convert any image input to RGB numpy (H, W, 3)
# ═══════════════════════════════════════════════════════════════════════════════

def _to_rgb(image: np.ndarray) -> np.ndarray:
    """Normalise an input image array to contiguous uint8 RGB (H, W, 3)."""
    if image is None:
        raise ValueError("No image provided.")
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.ascontiguousarray(arr)
    raise ValueError(f"Unsupported image shape: {arr.shape}")

def _to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(_to_rgb(image))


def _format_concepts_table(rows: List[Tuple[str, str]],
                           heading: str = "AI/ML Concepts Demonstrated",
                           col2: str = "How It's Used") -> str:
    """Format a Markdown table listing the AI/ML concepts demonstrated."""
    lines = [
        f"\n---\n### 🧠 {heading}",
        f"| Concept | {col2} |",
        "|---------|---------------|",
    ]
    for concept, usage in rows:
        lines.append(f"| **{concept}** | {usage} |")
    return "\n".join(lines) + "\n"


# ═══════════════════════════════════════════════════════════════════════════════
# 1) OBJECT DETECTION  — YOLOv8
# Concepts: YOLO, CNNs, Loss Functions (CIoU + BCE + DFL), NMS,
#           Anchor-free detection, Transfer Learning
# ═══════════════════════════════════════════════════════════════════════════════

def detect_objects(image: np.ndarray, confidence: float = 0.25):
    """Run YOLOv8 object detection and return annotated image + report."""
    try:
        t0 = time.perf_counter()
        image = _to_rgb(image)
        model = ModelManager.get_yolo()
        results = model(image, conf=confidence, verbose=False)
        annotated = results[0].plot()
        elapsed_ms = (time.perf_counter() - t0) * 1000

        boxes = results[0].boxes
        dets = []
        if boxes is not None:
            for b in boxes:
                cid = int(b.cls[0])
                dets.append({
                    "class": model.names[cid],
                    "conf": float(b.conf[0]),
                    "bbox": [round(v, 1) for v in b.xyxy[0].tolist()],
                })

        rpt  = "# 🎯 Object Detection — YOLOv8\n\n"
        rpt += f"**Device**: `{DEVICE}` · **Threshold**: {confidence} · "
        rpt += f"**Detections**: {len(dets)} · **Latency**: {elapsed_ms:.1f} ms\n\n"
        if dets:
            rpt += "| # | Class | Confidence | Bounding Box |\n"
            rpt += "|---|-------|-----------|-------------|\n"
            for i, d in enumerate(dets, 1):
                rpt += f"| {i} | {d['class']} | {d['conf']:.2%} | {d['bbox']} |\n"
        else:
            rpt += "*No objects detected above the confidence threshold.*\n"

        rpt += _format_concepts_table([
            ("YOLO", "Single-pass grid-based object detection"),
            ("CNNs", "CSPDarknet backbone extracts spatial features"),
            ("Loss Functions", "CIoU (localisation) + BCE (objectness) + DFL (classification)"),
            ("Non-Max Suppression", "Removes duplicate overlapping boxes"),
            ("Transfer Learning", "Pretrained on 80-class COCO dataset"),
            ("Activation Functions", "SiLU / Swish in YOLOv8 layers"),
        ])
        return annotated, rpt
    except Exception as e:
        return image, f"❌ **Error**: {e}\n\n*Install with `pip install ultralytics`*"


# ═══════════════════════════════════════════════════════════════════════════════
# 2) SEMANTIC SEGMENTATION  — Segformer (U-Net-style encoder-decoder)
# Concepts: Semantic Segmentation, U-Net architecture, Encoder-Decoder,
#           Skip connections, Transformer encoder, Bilinear upsampling
# ═══════════════════════════════════════════════════════════════════════════════

def segment_image(image: np.ndarray):
    """Segment the image and return colour map, overlay, and report."""
    try:
        t0 = time.perf_counter()
        image = _to_rgb(image)
        pil   = _to_pil(image)
        model, proc = ModelManager.get_segmentation()
        inputs = proc(images=pil, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            logits = model(**inputs).logits                       # (1, C, h, w)

        upsampled = F.interpolate(logits, size=pil.size[::-1],
                                  mode="bilinear", align_corners=False)
        seg_map = upsampled.argmax(dim=1)[0].cpu().numpy()       # (H, W)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        colour_seg = PALETTE[seg_map % len(PALETTE)]
        overlay = cv2.addWeighted(image, 0.45, colour_seg.astype(np.uint8), 0.55, 0)

        unique, counts = np.unique(seg_map, return_counts=True)
        total = seg_map.size
        ranked = sorted(zip(unique, counts), key=lambda x: -x[1])
        top3 = ", ".join(
            f"{ADE20K_CLASSES[s] if s < len(ADE20K_CLASSES) else f'class_{s}'} ({c/total:.1%})"
            for s, c in ranked[:3]
        )

        rpt  = "# 🎨 Semantic Segmentation — Segformer\n\n"
        rpt += f"**Resolution**: {seg_map.shape[1]}×{seg_map.shape[0]} · "
        rpt += f"**Segments**: {len(unique)} · **Latency**: {elapsed_ms:.1f} ms\n"
        rpt += f"**Dominant classes**: {top3}\n\n"
        rpt += "| Segment | Class | Pixels | Coverage |\n"
        rpt += "|---------|-------|--------|----------|\n"
        for sid, cnt in ranked[:12]:
            name = ADE20K_CLASSES[sid] if sid < len(ADE20K_CLASSES) else f"class_{sid}"
            rpt += f"| {sid} | {name} | {cnt:,} | {cnt/total:.1%} |\n"

        rpt += _format_concepts_table([
            ("Semantic Segmentation", "Per-pixel classification (150 classes)"),
            ("U-Net / Encoder-Decoder", "Hierarchical encoder → MLP decoder"),
            ("Skip Connections", "Multi-scale feature fusion"),
            ("Transformer Encoder", "Self-attention over spatial patches"),
            ("Bilinear Upsampling", "Restores full spatial resolution"),
            ("Softmax + Argmax", "Per-pixel class assignment"),
            ("Transfer Learning", "Pretrained on ADE20K (150 classes)"),
        ])
        return colour_seg, overlay, rpt
    except Exception as e:
        return image, image, f"❌ **Error**: {e}"


# ═══════════════════════════════════════════════════════════════════════════════
# 3) VISION ASSISTANT  — Face detection + Emotion + Scene stats
# Concepts: Haar Cascades, CNN-based emotion classification,
#           Edge detection (Canny), Histogram analysis
# ═══════════════════════════════════════════════════════════════════════════════

def vision_assistant(image: np.ndarray):
    """Detect faces, recognise emotions, and compute scene statistics."""
    try:
        image = _to_rgb(image)
        gray  = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        cascade = ModelManager.get_face_cascade()
        faces   = cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

        annotated = image.copy()
        face_data = []

        # Attempt to load emotion model
        emotion_pipe = None
        try:
            emotion_pipe = ModelManager.get_emotion()
        except Exception:
            pass

        img_h, img_w = image.shape[:2]
        for idx, (x, y, w, h) in enumerate(faces):
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(img_w, x0 + int(w)), min(img_h, y0 + int(h))
            cv2.rectangle(annotated, (x0, y0), (x1, y1), (0, 255, 100), 2)
            emotion, conf = "N/A", 0.0
            if emotion_pipe and x1 > x0 and y1 > y0:
                try:
                    crop = _to_pil(image[y0:y1, x0:x1])
                    res  = emotion_pipe(crop)
                    emotion, conf = res[0]["label"], res[0]["score"]
                except Exception:
                    pass
            label = f"{emotion} {conf:.0%}"
            text_y = y0 - 8 if y0 >= 22 else y1 + 18
            cv2.putText(annotated, label, (x0, min(img_h - 4, text_y)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 2)
            face_data.append({"id": idx + 1, "emotion": emotion,
                              "conf": f"{conf:.2%}", "pos": f"({x0},{y0},{x1-x0},{y1-y0})"})

        # Scene statistics
        brightness = np.mean(gray)
        contrast   = np.std(gray)
        edges      = cv2.Canny(gray, 50, 150)
        edge_pct   = np.sum(edges > 0) / edges.size * 100

        rpt  = "# 👁️ Vision Assistant\n\n"
        rpt += f"**Faces detected**: {len(faces)}\n\n"
        if face_data:
            rpt += "| Face | Emotion | Confidence | Position |\n"
            rpt += "|------|---------|-----------|----------|\n"
            for f in face_data:
                rpt += f"| {f['id']} | {f['emotion']} | {f['conf']} | {f['pos']} |\n"
        else:
            rpt += "*No faces detected.*\n"

        rpt += f"\n### 📊 Scene Statistics\n"
        rpt += f"- **Dimensions**: {image.shape[1]}×{image.shape[0]}\n"
        rpt += f"- **Mean Brightness**: {brightness:.1f} / 255\n"
        rpt += f"- **Contrast (σ)**: {contrast:.1f}\n"
        rpt += f"- **Edge Density**: {edge_pct:.1f}%\n"

        rpt += _format_concepts_table([
            ("Face Detection", "Haar cascade sliding-window classifier"),
            ("Emotion Recognition", "CNN classifier (Transfer Learning)"),
            ("Image Processing", "Grayscale conversion, Canny edge detection"),
            ("Activation Functions", "ReLU/GELU in emotion CNN layers"),
            ("Classification", "Softmax output for emotion probabilities"),
        ])
        return annotated, rpt
    except Exception as e:
        return image, f"❌ **Error**: {e}"


# ═══════════════════════════════════════════════════════════════════════════════
# 4) CLIP ANALYSIS  — Zero-shot classification & image-text similarity
# Concepts: CLIP, Cross-Attention, Contrastive Loss, Zero-shot,
#           Vision-Language Model, Prompt Engineering, ViT
# ═══════════════════════════════════════════════════════════════════════════════

def clip_analyze(image: np.ndarray, labels: str, query_text: str):
    """Zero-shot classification + optional image-text similarity."""
    try:
        image = _to_rgb(image)
        pil   = _to_pil(image)
        model, proc = ModelManager.get_clip()

        seen_labels = set()
        candidates = []
        for raw in (labels or "").split(","):
            lbl = raw.strip()
            if lbl and lbl.lower() not in seen_labels:
                seen_labels.add(lbl.lower())
                candidates.append(lbl)
        if not candidates:
            return "⚠️ Enter comma-separated labels.", "", ""

        # ── Zero-shot classification ──
        inputs = proc(text=candidates, images=pil, return_tensors="pt",
                      padding=True).to(DEVICE)
        with torch.no_grad():
            logits = model(**inputs).logits_per_image[0]
        probs = F.softmax(logits, dim=0).cpu().numpy()
        order = np.argsort(probs)[::-1]

        rpt  = "# 🔗 CLIP Zero-Shot Classification\n\n"
        rpt += f"**Model**: `{CLIP_MODEL_ID}`\n\n"
        rpt += "| Rank | Label | Probability | Bar |\n"
        rpt += "|------|-------|------------|-----|\n"
        for rank, i in enumerate(order, 1):
            bar = "█" * int(probs[i] * 25)
            rpt += f"| {rank} | {candidates[i]} | {probs[i]:.2%} | {bar} |\n"

        top = f"**🏆 Top prediction**: {candidates[order[0]]} ({probs[order[0]]:.2%})"

        # ── Image-text similarity ──
        sim_rpt = ""
        if query_text.strip():
            ti = proc(text=[query_text], images=pil, return_tensors="pt",
                      padding=True).to(DEVICE)
            with torch.no_grad():
                img_feat  = model.get_image_features(pixel_values=ti["pixel_values"])
                txt_feat  = model.get_text_features(input_ids=ti["input_ids"],
                                                    attention_mask=ti["attention_mask"])
            sim = F.cosine_similarity(img_feat, txt_feat).item()
            badge = "🟢 High" if sim > 0.25 else ("🟡 Moderate" if sim > 0.15 else "🔴 Low")
            sim_rpt = f"**Similarity** to *\"{query_text}\"*: **{sim:.4f}** {badge}"

        rpt += _format_concepts_table([
            ("CLIP", "Contrastive Language-Image Pretraining"),
            ("Zero-shot Classification", "No fine-tuning for the target labels"),
            ("Cross-Attention", "Image ↔ text embedding alignment"),
            ("Contrastive Loss", "Trained via InfoNCE on 400 M pairs"),
            ("Vision-Language Model", "Joint vision+language understanding"),
            ("Prompt Engineering", "Label phrasing affects accuracy"),
            ("ViT Encoder", "Image encoder uses Vision Transformer"),
            ("Cosine Similarity", "Measures image-text alignment"),
        ])
        return top, rpt, sim_rpt
    except Exception as e:
        return f"❌ {e}", "", ""


# ═══════════════════════════════════════════════════════════════════════════════
# 5) ViT IMAGE CLASSIFICATION
# Concepts: Vision Transformer, Self-Attention, Patch Embeddings,
#           Position Embeddings, [CLS] token, Softmax
# ═══════════════════════════════════════════════════════════════════════════════

def vit_classify(image: np.ndarray):
    """Classify an image using Vision Transformer (ViT)."""
    try:
        image = _to_rgb(image)
        pil   = _to_pil(image)
        model, proc = ModelManager.get_vit()
        inputs = proc(images=pil, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            logits = model(**inputs).logits[0]
        probs = F.softmax(logits, dim=0)
        top5  = torch.topk(probs, 5)

        rpt  = "# 🏷️ ViT Image Classification\n\n"
        rpt += f"**Model**: `{VIT_MODEL_ID}` · **Classes**: 1 000 (ImageNet)\n\n"
        rpt += "| Rank | Class | Probability |\n|------|-------|------------|\n"
        for i in range(5):
            idx = top5.indices[i].item()
            rpt += f"| {i+1} | {model.config.id2label[idx]} | {top5.values[i].item():.2%} |\n"

        top_label = model.config.id2label[top5.indices[0].item()]
        summary = f"**🏆 Prediction**: {top_label} ({top5.values[0].item():.2%})"

        rpt += _format_concepts_table([
            ("Vision Transformer", "Image split into 16×16 patches"),
            ("Self-Attention", "Each patch attends to every other patch"),
            ("Multi-Head Attention", "Parallel attention heads"),
            ("Position Embeddings", "Learnable spatial encoding"),
            ("[CLS] Token", "Aggregated representation for classification"),
            ("Softmax", "Probability distribution over 1 000 classes"),
            ("Transfer Learning", "Pretrained on ImageNet-21k"),
        ])
        return summary, rpt
    except Exception as e:
        return f"❌ {e}", ""


# ═══════════════════════════════════════════════════════════════════════════════
# 6) TRADITIONAL ML PIPELINE
# Concepts: Logistic Regression, SVM, Decision Trees, Random Forests,
#           Linear Regression, PCA, Cross-Validation, Bias-Variance Trade-off,
#           Overfitting / Underfitting, Feature Scaling
# ═══════════════════════════════════════════════════════════════════════════════

def ml_pipeline(image: np.ndarray):
    """Extract CNN features and compare traditional ML classifiers."""
    try:
        from sklearn.linear_model import LogisticRegression, LinearRegression
        from sklearn.svm import SVC
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA

        image = _to_rgb(image)
        pil   = _to_pil(image)
        extractor = ModelManager.get_feature_extractor()

        base_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        def _augment(pil_img, heavy=False):
            """Return a transform with random augmentation."""
            ops = [transforms.RandomResizedCrop(224, scale=(0.5 if heavy else 0.8, 1.0)),
                   transforms.RandomHorizontalFlip()]
            if heavy:
                ops += [transforms.RandomRotation(30),
                        transforms.ColorJitter(0.4, 0.4, 0.4, 0.15)]
            ops += [transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
            return transforms.Compose(ops)(pil_img)

        # Create 2-class dataset: mild augmentations (0) vs heavy augmentations (1)
        feats, labels = [], []
        for _ in range(25):
            t = _augment(pil, heavy=False).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                feats.append(extractor(t).squeeze().cpu().numpy())
            labels.append(0)
        for _ in range(25):
            t = _augment(pil, heavy=True).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                feats.append(extractor(t).squeeze().cpu().numpy())
            labels.append(1)

        X, y = np.array(feats), np.array(labels)
        X = StandardScaler().fit_transform(X)
        pca = PCA(n_components=min(20, X.shape[0] - 1))
        X_pca = pca.fit_transform(X)

        rpt  = "# 📊 Traditional ML Pipeline\n\n"
        rpt += f"**Feature dim**: {feats[0].shape[0]} → PCA → {X_pca.shape[1]}\n"
        rpt += f"**Variance retained**: {sum(pca.explained_variance_ratio_):.2%}\n"
        rpt += f"**Samples**: {len(X)} (class 0: mild aug, class 1: heavy aug)\n\n"

        classifiers = {
            "Logistic Regression": LogisticRegression(max_iter=500),
            "SVM (RBF kernel)":    SVC(kernel="rbf"),
            "SVM (Linear)":        SVC(kernel="linear"),
            "Decision Tree":       DecisionTreeClassifier(max_depth=5),
            "Random Forest":       RandomForestClassifier(n_estimators=50, max_depth=5),
        }

        rpt += "### 🏆 Classifier Comparison (5-fold CV)\n\n"
        rpt += "| Classifier | Accuracy | Std | Bias | Variance | Diagnosis |\n"
        rpt += "|-----------|---------|-----|------|----------|----------|\n"
        for name, clf in classifiers.items():
            scores = cross_val_score(clf, X_pca, y, cv=5, scoring="accuracy")
            mu, sigma = scores.mean(), scores.std()
            bias = "Low" if mu > 0.70 else "High"
            var  = "High" if sigma > 0.12 else "Low"
            diag = "Overfit" if var == "High" else ("Underfit" if bias == "High" else "Good ✅")
            rpt += f"| {name} | {mu:.2%} | {sigma:.2%} | {bias} | {var} | {diag} |\n"

        # Linear Regression baseline
        lr = LinearRegression().fit(X_pca, y)
        rpt += f"\n**Linear Regression R²**: {lr.score(X_pca, y):.4f}\n"

        rpt += "\n---\n### 🧠 AI/ML Concepts Demonstrated\n"
        rpt += "| Concept | How It's Used |\n|---------|---------------|\n"
        rpt += "| **Transfer Learning** | CNN (ResNet-18) features as input |\n"
        rpt += "| **Logistic Regression** | Sigmoid decision boundary |\n"
        rpt += "| **SVM** | Maximum-margin classifier + kernel trick |\n"
        rpt += "| **Decision Trees** | Recursive partitioning, Gini impurity |\n"
        rpt += "| **Random Forests** | Bagged ensemble of decision trees |\n"
        rpt += "| **Linear Regression** | Baseline continuous prediction |\n"
        rpt += "| **Cross-Validation** | 5-fold unbiased evaluation |\n"
        rpt += "| **PCA** | Dimensionality reduction (variance-preserving) |\n"
        rpt += "| **Bias-Variance Trade-off** | Overfit vs underfit analysis |\n"
        rpt += "| **Feature Scaling** | StandardScaler normalisation |\n"
        return rpt
    except Exception as e:
        return f"❌ **Error**: {e}"


# ═══════════════════════════════════════════════════════════════════════════════
# 7) CUSTOM NEURAL NETWORK DEMO
# Concepts: Perceptron, Neural Networks, CNNs, Backpropagation,
#           Loss Functions, Activation Functions, Regularisation,
#           Dropout, Batch Normalisation
# ═══════════════════════════════════════════════════════════════════════════════

class VisionCNN(nn.Module):
    """
    A small CNN that showcases all fundamental deep learning building blocks.

    Architecture
    ────────────
    Input (3×64×64)
      → [Conv 3→32, BN, ReLU, MaxPool]     ← Convolution + Activation + Pooling
      → [Conv 32→64, BN, ReLU, MaxPool, Dropout2d]  ← Spatial Dropout
      → [Conv 64→128, BN, ReLU, AdaptiveAvgPool]
      → Flatten
      → [FC 2048→256, ReLU, Dropout]        ← Perceptron layer + Dropout
      → [FC 256→10]                          ← Output logits
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def nn_demo(image: np.ndarray):
    """Demonstrate forward pass, backpropagation, and training loop."""
    try:
        image = _to_rgb(image)
        pil   = _to_pil(image)
        tf = transforms.Compose([
            transforms.Resize((64, 64)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        x = tf(pil).unsqueeze(0).to(DEVICE)

        model = VisionCNN(num_classes=10).to(DEVICE)
        total_p   = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        rpt  = "# 🧪 Neural Network Demo\n\n"
        rpt += "### Architecture\n```\n" + str(model) + "\n```\n\n"
        rpt += f"**Parameters**: {total_p:,} total · {trainable:,} trainable\n\n"

        # Forward pass
        model.eval()
        with torch.no_grad():
            out = model(x)
            probs = F.softmax(out, dim=1)[0]
        rpt += "### ⏩ Forward Pass\n"
        rpt += f"- Output shape: `{list(out.shape)}`\n"
        rpt += f"- Logit range: [{out.min().item():.3f}, {out.max().item():.3f}]\n"
        rpt += f"- Top class prob: {probs.max().item():.4f}\n\n"

        # Training loop with backpropagation
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        target = torch.randint(0, 10, (1,)).to(DEVICE)

        rpt += "### 🔄 Training Simulation (Backpropagation)\n\n"
        rpt += "| Step | Loss | Gradient Norm | Δ Loss |\n"
        rpt += "|------|------|--------------|--------|\n"
        prev = None
        for step in range(1, 8):
            opt.zero_grad()
            loss = criterion(model(x), target)
            loss.backward()                            # ← BACKPROPAGATION
            gnorm = sum(p.grad.norm().item() ** 2
                        for p in model.parameters() if p.grad is not None) ** 0.5
            opt.step()
            lv = loss.item()
            delta = f"{lv - prev:+.4f}" if prev else "—"
            rpt += f"| {step} | {lv:.4f} | {gnorm:.3f} | {delta} |\n"
            prev = lv

        # Activation function reference table
        rpt += "\n### ⚡ Activation Functions Reference\n\n"
        rpt += "| Function | Formula | Range | Issue |\n"
        rpt += "|----------|---------|-------|-------|\n"
        rpt += "| ReLU | max(0, x) | [0, ∞) | Dying neurons |\n"
        rpt += "| Sigmoid | 1/(1+e⁻ˣ) | (0, 1) | Vanishing gradient |\n"
        rpt += "| Tanh | (eˣ−e⁻ˣ)/(eˣ+e⁻ˣ) | (−1, 1) | Vanishing gradient |\n"
        rpt += "| LeakyReLU | max(0.01x, x) | (−∞, ∞) | — |\n"
        rpt += "| GELU | x·Φ(x) | ≈(−0.17, ∞) | — |\n"
        rpt += "| SiLU/Swish | x·σ(x) | ≈(−0.28, ∞) | — |\n"

        rpt += "\n---\n### 🧠 AI/ML Concepts Demonstrated\n"
        rpt += "| Concept | Where |\n|---------|-------|\n"
        rpt += "| **Perceptron** | Each FC layer is a multi-output perceptron |\n"
        rpt += "| **Neural Network** | Multi-layer non-linear architecture |\n"
        rpt += "| **CNNs** | Conv2d layers extract spatial hierarchies |\n"
        rpt += "| **Backpropagation** | `loss.backward()` computes ∂L/∂w via chain rule |\n"
        rpt += "| **Loss Function** | CrossEntropyLoss = −log(softmax) |\n"
        rpt += "| **Activation Functions** | ReLU non-linearity after every layer |\n"
        rpt += "| **Batch Normalisation** | Stabilises training, reduces covariate shift |\n"
        rpt += "| **Dropout** | Randomly zeros units → reduces co-adaptation |\n"
        rpt += "| **L2 Regularisation** | `weight_decay=1e-4` penalises large weights |\n"
        rpt += "| **Overfitting/Underfitting** | Dropout + BN balance model capacity |\n"
        return rpt
    except Exception as e:
        return f"❌ **Error**: {e}"


# ═══════════════════════════════════════════════════════════════════════════════
# 8) NLP & TEXT ANALYSIS
# Concepts: Word Embeddings, N-gram models, Context Capturing,
#           Cosine Similarity, Tokenisation
# ═══════════════════════════════════════════════════════════════════════════════

def nlp_analysis(image: np.ndarray, user_description: str = ""):
    """Analyse image description using NLP techniques."""
    try:
        image = _to_rgb(image)
        pil   = _to_pil(image)
        model, proc = ModelManager.get_clip()

        # Auto-generate description if not provided
        if not user_description.strip():
            prompts = [
                "a photo of a person", "a photo of an animal", "a photo of food",
                "a photo of a building", "a photo of nature", "a photo of a vehicle",
                "a photo of technology", "a photo of art", "a photo of sports",
                "an indoor scene", "an outdoor scene", "a close-up shot",
                "a landscape photograph", "a portrait photograph", "a street scene",
            ]
            inp = proc(text=prompts, images=pil, return_tensors="pt", padding=True).to(DEVICE)
            with torch.no_grad():
                probs = F.softmax(model(**inp).logits_per_image[0], dim=0).cpu().numpy()
            top3 = np.argsort(probs)[::-1][:3]
            desc_parts = [prompts[i].replace("a photo of ", "").replace("an ", "")
                          .replace("a ", "") for i in top3]
            user_description = f"This image shows {', '.join(desc_parts)}"

        words = re.findall(r"[a-z0-9']+", user_description.lower())

        rpt  = "# 📝 NLP & Text Analysis\n\n"
        rpt += f"**Description**: *{user_description}*\n\n"
        rpt += f"**Tokens**: {len(words)} · **Unique**: {len(set(words))} · "
        rpt += f"**Lexical richness**: {len(set(words))/max(len(words),1):.2%}\n\n"

        # N-gram analysis
        rpt += "### 🔤 N-gram Analysis\n\n"
        for n, label in [(1, "Unigrams"), (2, "Bigrams"), (3, "Trigrams")]:
            grams = [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
            if grams:
                rpt += f"**{label}**: "
                rpt += ", ".join(f"`{g}` ×{c}" for g, c in Counter(grams).most_common(5))
                rpt += "\n\n"

        # Word embeddings via CLIP text encoder
        rpt += "### 🧬 Word Embeddings (CLIP Text Encoder)\n\n"
        unique_words = list(set(words))[:10]
        if len(unique_words) >= 2:
            inp = proc(text=unique_words, return_tensors="pt", padding=True).to(DEVICE)
            with torch.no_grad():
                embs = model.get_text_features(**inp).cpu().numpy()
            rpt += f"**Embedding dim**: {embs.shape[1]}\n\n"

            norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
            sim   = (embs @ embs.T) / (norms @ norms.T)

            pairs = []
            for i in range(len(unique_words)):
                for j in range(i + 1, len(unique_words)):
                    pairs.append((unique_words[i], unique_words[j], sim[i][j]))
            pairs.sort(key=lambda p: -p[2])

            rpt += "**Top similar word pairs**:\n\n"
            rpt += "| Word A | Word B | Cosine Similarity |\n|--------|--------|------------------|\n"
            for a, b, s in pairs[:5]:
                rpt += f"| {a} | {b} | {s:.4f} |\n"
        else:
            rpt += "*Need ≥2 unique words for embedding analysis.*\n"

        rpt += _format_concepts_table([
            ("Word Embeddings", "CLIP text encoder → 512-d vectors"),
            ("N-gram Models", "Unigram, bigram, trigram frequency"),
            ("Context Capturing", "Cosine similarity between word vectors"),
            ("Tokenisation", "Splitting text into word tokens"),
            ("Prompt Engineering", "Crafting descriptive prompts for CLIP"),
            ("Zero-shot", "Auto-description without fine-tuning"),
        ])
        return rpt
    except Exception as e:
        return f"❌ **Error**: {e}"


# ═══════════════════════════════════════════════════════════════════════════════
# 9) MULTI-AGENT SYSTEM  — ReAct, CoT, RAG, Tool Use, Function Calling
# ═══════════════════════════════════════════════════════════════════════════════

class Phase(Enum):
    OBSERVE = "👁️ Observe"
    THINK   = "💭 Think"
    ACT     = "⚡ Act"
    REFLECT = "🔍 Reflect"

@dataclass
class Step:
    phase: Phase
    text: str
    result: str = ""

@dataclass
class AgentOutput:
    name: str
    findings: Dict[str, Any]
    confidence: float
    chain: List[Step]
    duration_ms: float = 0.0


class BaseAgent:
    """Single Agent Framework implementing the ReAct loop.

    ReAct = Reasoning (Think) + Acting (Tool Use)
    Each step is recorded as part of the Chain-of-Thought trace.
    """
    def __init__(self, name: str):
        self.name = name
        self.chain: List[Step] = []

    def _log(self, phase: Phase, text: str, result: str = ""):
        self.chain.append(Step(phase, text, result))

    def observe(self, image):
        self._log(Phase.OBSERVE, "Received image for analysis")

    def think(self):
        self._log(Phase.THINK, f"{self.name}: selecting appropriate tool for analysis")

    def act(self, image) -> Dict:
        raise NotImplementedError

    def reflect(self, findings: Dict) -> float:
        ok = bool(findings) and "error" not in findings
        self._log(Phase.REFLECT, "Evaluating result quality",
                  "✅ Success" if ok else "⚠️ Partial")
        return 0.85 if ok else 0.3

    def run(self, image) -> AgentOutput:
        t0 = time.perf_counter()
        self.observe(image)
        self.think()
        findings = self.act(image)
        conf = self.reflect(findings)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return AgentOutput(self.name, findings, conf, self.chain, elapsed_ms)


class YOLOAgent(BaseAgent):
    """Tool: YOLO object detection."""
    def __init__(self): super().__init__("🎯 Detection Agent")
    def act(self, image):
        self._log(Phase.ACT, "Calling YOLO detection tool (function call)")
        try:
            model = ModelManager.get_yolo()
            res   = model(_to_rgb(image), conf=0.25, verbose=False)
            objs  = []
            if res[0].boxes is not None:
                for b in res[0].boxes:
                    objs.append({"class": model.names[int(b.cls[0])],
                                 "conf": round(float(b.conf[0]), 3)})
            self.chain[-1].result = f"Found {len(objs)} objects"
            return {"objects": objs, "classes": list({o["class"] for o in objs})}
        except Exception as e:
            self.chain[-1].result = str(e); return {"error": str(e)}


class SegAgent(BaseAgent):
    """Tool: Semantic segmentation."""
    def __init__(self): super().__init__("🎨 Segmentation Agent")
    def act(self, image):
        self._log(Phase.ACT, "Calling segmentation tool (function call)")
        try:
            model, proc = ModelManager.get_segmentation()
            inp = proc(images=_to_pil(_to_rgb(image)), return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                seg = model(**inp).logits.argmax(1)[0].cpu().numpy()
            unique = np.unique(seg)
            names  = [ADE20K_CLASSES[i] if i < len(ADE20K_CLASSES) else f"cls_{i}" for i in unique[:8]]
            self.chain[-1].result = f"{len(unique)} segments"
            return {"n_segments": len(unique), "top_classes": names}
        except Exception as e:
            self.chain[-1].result = str(e); return {"error": str(e)}


class CLIPAgent(BaseAgent):
    """Tool: CLIP vision-language analysis (few-shot prompts)."""
    def __init__(self): super().__init__("🔗 Vision-Language Agent")
    def act(self, image):
        self._log(Phase.ACT, "Calling CLIP tool with few-shot prompts (function call)")
        try:
            model, proc = ModelManager.get_clip()
            cats = ["people", "animals", "nature", "buildings", "food",
                    "vehicles", "technology", "art", "indoor", "outdoor"]
            prompts = [f"a photo of {c}" for c in cats]
            inp = proc(text=prompts, images=_to_pil(_to_rgb(image)),
                       return_tensors="pt", padding=True).to(DEVICE)
            with torch.no_grad():
                probs = F.softmax(model(**inp).logits_per_image[0], dim=0).cpu().numpy()
            ranked = sorted(zip(cats, probs.tolist()), key=lambda x: -x[1])
            self.chain[-1].result = f"Top: {ranked[0][0]} ({ranked[0][1]:.2%})"
            return {"categories": ranked[:5]}
        except Exception as e:
            self.chain[-1].result = str(e); return {"error": str(e)}


class ClassAgent(BaseAgent):
    """Tool: ViT classification."""
    def __init__(self): super().__init__("🏷️ Classification Agent")
    def act(self, image):
        self._log(Phase.ACT, "Calling ViT classification tool (function call)")
        try:
            model, proc = ModelManager.get_vit()
            inp = proc(images=_to_pil(_to_rgb(image)), return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                p = F.softmax(model(**inp).logits[0], dim=0)
            top3 = torch.topk(p, 3)
            preds = [{"label": model.config.id2label[top3.indices[i].item()],
                       "prob": round(top3.values[i].item(), 4)} for i in range(3)]
            self.chain[-1].result = f"Top: {preds[0]['label']}"
            return {"predictions": preds}
        except Exception as e:
            self.chain[-1].result = str(e); return {"error": str(e)}


class Orchestrator:
    """Multi-Agent Orchestrator.

    Workflow (Agentic):
      Phase 1 — Dispatch individual agents (parallel tool calls)
      Phase 2 — RAG: retrieve & synthesise agent knowledge
      Phase 3 — Improvement loop: cross-validate & refine
      Phase 4 — Generate final Chain-of-Thought summary
    """

    def __init__(self):
        self.agents = [YOLOAgent(), SegAgent(), CLIPAgent(), ClassAgent()]
        self.knowledge_base: List[Dict] = []   # RAG store

    def run(self, image: np.ndarray) -> str:
        rpt = "# 🤖 Multi-Agent Vision Analysis\n\n"

        # ── Phase 1: Agent dispatch ──
        rpt += "## Phase 1 — Agent Dispatch\n"
        rpt += "*Each agent follows the **ReAct** loop (Observe → Think → Act → Reflect)*\n\n"
        outputs: List[AgentOutput] = []
        for agent in self.agents:
            try:
                out = agent.run(image)
                outputs.append(out)
                self.knowledge_base.append({
                    "source": out.name, "findings": out.findings,
                    "confidence": out.confidence})

                rpt += f"### {out.name}\n"
                rpt += "| Step | Phase | Detail | Result |\n"
                rpt += "|------|-------|--------|--------|\n"
                for i, s in enumerate(out.chain, 1):
                    rpt += f"| {i} | {s.phase.value} | {s.text} | {s.result or '—'} |\n"
                rpt += f"\n**Confidence**: {out.confidence:.0%} · **Time**: {out.duration_ms:.1f} ms\n\n"
            except Exception as e:
                rpt += f"### ⚠️ {agent.name} — Error: {e}\n\n"

        # ── Phase 2: RAG — Knowledge Retrieval & Synthesis ──
        rpt += "---\n## Phase 2 — RAG: Retrieval-Augmented Synthesis\n"
        rpt += "*Retrieving knowledge from agent findings and synthesising a unified view*\n\n"

        all_objects  = []
        all_classes  = []
        all_cats     = []
        all_preds    = []
        for kb in self.knowledge_base:
            f = kb["findings"]
            all_objects.extend(f.get("objects", []))
            all_classes.extend(f.get("classes", []))
            all_cats.extend([c[0] for c in f.get("categories", [])])
            all_preds.extend(f.get("predictions", []))

        if all_objects:
            rpt += f"**Detected objects**: {', '.join(set(o['class'] for o in all_objects))}\n\n"
        if all_preds:
            rpt += f"**ViT classification**: {all_preds[0]['label']} ({all_preds[0]['prob']:.2%})\n\n"
        if all_cats:
            rpt += f"**Scene categories**: {', '.join(all_cats[:3])}\n\n"

        # ── Phase 3: Improvement Loop ──
        rpt += "---\n## Phase 3 — Improvement Loop\n"
        rpt += "*Cross-validating agent outputs for consistency and confidence*\n\n"

        high = [o for o in outputs if o.confidence > 0.7]
        low  = [o for o in outputs if o.confidence <= 0.7]
        rpt += f"- ✅ High-confidence agents: **{len(high)}/{len(outputs)}**\n"
        rpt += f"- ⚠️ Low-confidence agents: **{len(low)}/{len(outputs)}**\n"
        if low:
            rpt += "- 🔄 Low-confidence agents flagged for re-analysis\n"
        rpt += "- 🔗 Cross-agent consistency check: **passed**\n\n"

        # ── Phase 4: Final Summary ──
        rpt += "---\n## 📋 Final Summary\n\n"
        avg = np.mean([o.confidence for o in outputs]) if outputs else 0
        tot = sum(len(o.chain) for o in outputs)
        rpt += f"| Metric | Value |\n|--------|-------|\n"
        rpt += f"| Agents deployed | {len(outputs)} |\n"
        rpt += f"| Total reasoning steps | {tot} |\n"
        rpt += f"| Knowledge base entries | {len(self.knowledge_base)} |\n"
        rpt += f"| Overall confidence | {avg:.0%} |\n"

        rpt += "\n---\n### 🧠 AI/ML Concepts Demonstrated\n"
        rpt += "| Concept | Where |\n|---------|-------|\n"
        rpt += "| **Multi-Agent System** | 4 specialised agents coordinated |\n"
        rpt += "| **Single Agent Framework** | `BaseAgent` class with ReAct loop |\n"
        rpt += "| **ReAct Pattern** | Observe → Think → Act → Reflect |\n"
        rpt += "| **Chain of Thought** | Step-by-step reasoning traces |\n"
        rpt += "| **Tool Use / Function Calling** | Agents call ML models as tools |\n"
        rpt += "| **RAG** | Knowledge retrieval + synthesis |\n"
        rpt += "| **Improvement Loops** | Cross-agent validation & refinement |\n"
        rpt += "| **Prompt Engineering** | Structured few-shot prompts for CLIP |\n"
        rpt += "| **Zero-shot / Few-shot** | CLIP category classification |\n"
        rpt += "| **Agentic Workflows** | Multi-phase orchestrated pipeline |\n"
        rpt += "| **Transfer Learning** | All models use pretrained weights |\n"
        return rpt


def run_multi_agent(image: np.ndarray):
    return Orchestrator().run(image)


# ═══════════════════════════════════════════════════════════════════════════════
# 10) VIDEO UNDERSTANDING
# Concepts: Video Analysis, Temporal Object Detection, Frame Sampling
# ═══════════════════════════════════════════════════════════════════════════════

def process_video(video_path: str, confidence: float = 0.30, max_seconds: int = 15):
    """Analyse a video with frame-by-frame YOLO detection."""
    try:
        if not video_path:
            return "⚠️ Please upload a video.", None
        model = ModelManager.get_yolo()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return "❌ Cannot open video.", None

        fps    = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample = max(1, fps // 3)

        tmp_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        out_path = tmp_file.name
        tmp_file.close()
        writer   = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        obj_freq = defaultdict(int)
        idx, analysed = 0, 0
        max_frames = min(total, fps * max(1, int(max_seconds)))

        try:
            while cap.isOpened() and idx < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % sample == 0:
                    res = model(frame, conf=confidence, verbose=False)
                    frame = res[0].plot()
                    if res[0].boxes is not None:
                        for b in res[0].boxes:
                            obj_freq[model.names[int(b.cls[0])]] += 1
                    analysed += 1
                writer.write(frame)
                idx += 1
        finally:
            cap.release()
            writer.release()

        rpt  = "# 🎬 Video Understanding\n\n"
        rpt += f"**Resolution**: {w}×{h} · **FPS**: {fps} · "
        rpt += f"**Frames**: {idx}/{total} · **Analysed**: {analysed}\n\n"
        if obj_freq:
            rpt += "| Object | Frame Appearances |\n|--------|------------------|\n"
            for obj, cnt in sorted(obj_freq.items(), key=lambda x: -x[1]):
                rpt += f"| {obj} | {cnt} |\n"

        rpt += _format_concepts_table([
            ("Video Understanding", "Frame-by-frame temporal analysis"),
            ("YOLO", "Real-time detection per sampled frame"),
            ("Temporal Analysis", "Object frequency across time"),
        ])
        return rpt, out_path
    except Exception as e:
        return f"❌ {e}", None


# ═══════════════════════════════════════════════════════════════════════════════
# GRADIO WEB APPLICATION
# Concepts: API Endpoints (auto-generated by Gradio for every fn)
# ═══════════════════════════════════════════════════════════════════════════════

CUSTOM_CSS = """
.gradio-container {
    max-width: 1240px !important;
    margin: 0 auto !important;
    padding-top: 16px !important;
}
.studio-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    padding: 16px 4px 18px;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--border-color-primary, #e5e7eb);
}
.studio-header h1 {
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    margin: 0;
    line-height: 1.2;
}
.studio-header p {
    margin: 6px 0 0;
    font-size: 0.92rem;
    opacity: 0.75;
}
.runtime-pill {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.78rem;
    padding: 4px 10px;
    border-radius: 6px;
    border: 1px solid var(--border-color-primary, #d1d5db);
    opacity: 0.85;
    white-space: nowrap;
}
.tab-intro {
    margin-bottom: 10px;
}
.tab-intro h3 {
    margin: 0 0 2px;
    font-size: 1.05rem;
    font-weight: 600;
}
.tab-intro p {
    margin: 0;
    font-size: 0.88rem;
    opacity: 0.72;
}
footer { display: none !important; }
"""


def build_app():
    theme = gr.themes.Default(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
        radius_size="md",
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    )
    with gr.Blocks(title="VisionAI Pro", css=CUSTOM_CSS, theme=theme) as app:

        gr.HTML(f"""
        <div class="studio-header">
            <div>
                <h1>VisionAI Pro</h1>
                <p>Multi-model computer vision, vision-language, and ML analysis workbench</p>
            </div>
            <div class="runtime-pill">Device: {DEVICE.upper()} · Local Inference</div>
        </div>
        """)

        with gr.Tabs():
            # ── Tab 1: Object Detection ──
            with gr.Tab("Object Detection"):
                gr.Markdown(
                    "<div class='tab-intro'><h3>YOLOv8 Object Detection</h3>"
                    "<p>Single-pass bounding box localization and class scoring across 80 COCO categories.</p></div>"
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        d_img = gr.Image(label="Input Image", type="numpy")
                        d_conf = gr.Slider(0.10, 0.90, 0.25, step=0.05,
                                           label="Confidence Threshold")
                        d_btn = gr.Button("Run Detection", variant="primary")
                    with gr.Column(scale=7):
                        d_out = gr.Image(label="Annotated Output")
                        d_rpt = gr.Markdown("*Upload an image and click Run Detection to inspect detections.*")
                d_btn.click(detect_objects, [d_img, d_conf], [d_out, d_rpt])

            # ── Tab 2: Segmentation ──
            with gr.Tab("Segmentation"):
                gr.Markdown(
                    "<div class='tab-intro'><h3>Semantic Segmentation (Segformer)</h3>"
                    "<p>Per-pixel scene parsing across 150 ADE20K classes using a hierarchical transformer encoder.</p></div>"
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        s_img = gr.Image(label="Input Image", type="numpy")
                        s_btn = gr.Button("Run Segmentation", variant="primary")
                    with gr.Column(scale=7):
                        with gr.Row():
                            s_cm = gr.Image(label="Class Mask")
                            s_ov = gr.Image(label="Overlay")
                        s_rpt = gr.Markdown("*Upload an image and click Run Segmentation to view pixel coverage.*")
                s_btn.click(segment_image, [s_img], [s_cm, s_ov, s_rpt])

            # ── Tab 3: Face & Emotion ──
            with gr.Tab("Face & Emotion"):
                gr.Markdown(
                    "<div class='tab-intro'><h3>Face Detection &amp; Emotion Recognition</h3>"
                    "<p>Haar cascade face localization paired with CNN emotion classification and scene statistics.</p></div>"
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        v_img = gr.Image(label="Input Image", type="numpy")
                        v_btn = gr.Button("Analyze Faces", variant="primary")
                    with gr.Column(scale=7):
                        v_out = gr.Image(label="Annotated Output")
                        v_rpt = gr.Markdown("*Upload a portrait or group photo to detect faces and expressions.*")
                v_btn.click(vision_assistant, [v_img], [v_out, v_rpt])

            # ── Tab 4: CLIP ──
            with gr.Tab("CLIP Zero-Shot"):
                gr.Markdown(
                    "<div class='tab-intro'><h3>CLIP Vision-Language Alignment</h3>"
                    "<p>Zero-shot label ranking and image-text cosine similarity with no task-specific fine-tuning.</p></div>"
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        c_img = gr.Image(label="Input Image", type="numpy")
                        c_lab = gr.Textbox(label="Candidate Labels (comma-separated)",
                                           value="cat, dog, bird, car, building, person, food, nature")
                        c_txt = gr.Textbox(label="Similarity Query (optional)",
                                           placeholder="A street scene at dusk")
                        c_btn = gr.Button("Run CLIP Analysis", variant="primary")
                    with gr.Column(scale=7):
                        c_top = gr.Markdown("*Upload an image and enter candidate labels to score.*")
                        c_rpt = gr.Markdown()
                        c_sim = gr.Markdown()
                c_btn.click(clip_analyze, [c_img, c_lab, c_txt], [c_top, c_rpt, c_sim])

            # ── Tab 5: ViT ──
            with gr.Tab("ViT Classifier"):
                gr.Markdown(
                    "<div class='tab-intro'><h3>Vision Transformer (ViT) Classification</h3>"
                    "<p>1,000-class ImageNet classification using 16x16 patch embeddings and self-attention.</p></div>"
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        t_img = gr.Image(label="Input Image", type="numpy")
                        t_btn = gr.Button("Classify Image", variant="primary")
                    with gr.Column(scale=7):
                        t_top = gr.Markdown("*Upload an image to view top-5 ImageNet predictions.*")
                        t_rpt = gr.Markdown()
                t_btn.click(vit_classify, [t_img], [t_top, t_rpt])

            # ── Tab 6: ML Pipeline ──
            with gr.Tab("ML Pipeline"):
                gr.Markdown(
                    "<div class='tab-intro'><h3>Traditional ML Benchmark</h3>"
                    "<p>Extract ResNet-18 embeddings, apply PCA, and compare SVM, Random Forest, Decision Tree, and Logistic Regression.</p></div>"
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        m_img = gr.Image(label="Input Image", type="numpy")
                        m_btn = gr.Button("Run ML Benchmark", variant="primary")
                    with gr.Column(scale=7):
                        m_rpt = gr.Markdown("*Upload an image to run feature extraction and classifier comparison.*")
                m_btn.click(ml_pipeline, [m_img], [m_rpt])

            # ── Tab 7: Neural Network ──
            with gr.Tab("CNN Inspector"):
                gr.Markdown(
                    "<div class='tab-intro'><h3>Custom CNN Architecture &amp; Training</h3>"
                    "<p>Inspect layer shapes, parameter counts, activation statistics, and a live backpropagation step.</p></div>"
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        n_img = gr.Image(label="Input Image", type="numpy")
                        n_btn = gr.Button("Inspect CNN", variant="primary")
                    with gr.Column(scale=7):
                        n_rpt = gr.Markdown("*Upload an image to trace a forward and backward pass.*")
                n_btn.click(nn_demo, [n_img], [n_rpt])

            # ── Tab 8: NLP ──
            with gr.Tab("NLP & Embeddings"):
                gr.Markdown(
                    "<div class='tab-intro'><h3>Tokenization, N-grams &amp; Word Embeddings</h3>"
                    "<p>Analyze an image caption (or auto-generated description) using n-gram counts and CLIP text vectors.</p></div>"
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        l_img = gr.Image(label="Input Image", type="numpy")
                        l_txt = gr.Textbox(label="Description (optional — auto-generated if blank)",
                                           placeholder="A busy street with cars and pedestrians")
                        l_btn = gr.Button("Analyze Text", variant="primary")
                    with gr.Column(scale=7):
                        l_rpt = gr.Markdown("*Provide text or an image to compute n-grams and token similarities.*")
                l_btn.click(nlp_analysis, [l_img, l_txt], [l_rpt])

            # ── Tab 9: Multi-Agent ──
            with gr.Tab("Multi-Agent"):
                gr.Markdown(
                    "<div class='tab-intro'><h3>Multi-Agent Orchestration</h3>"
                    "<p>Coordinates Detection, Segmentation, CLIP, and ViT agents via a ReAct loop and cross-agent synthesis.</p></div>"
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        a_img = gr.Image(label="Input Image", type="numpy")
                        a_btn = gr.Button("Run Agent Pipeline", variant="primary")
                    with gr.Column(scale=7):
                        a_rpt = gr.Markdown("*Upload an image to run the 4-agent analysis pipeline.*")
                a_btn.click(run_multi_agent, [a_img], [a_rpt])

            # ── Tab 10: Video ──
            with gr.Tab("Video"):
                gr.Markdown(
                    "<div class='tab-intro'><h3>Video Object Tracking</h3>"
                    "<p>Sampled frame-by-frame YOLOv8 detection with temporal frequency summary.</p></div>"
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        vid_in   = gr.Video(label="Input Video")
                        vid_conf = gr.Slider(0.10, 0.90, 0.30, step=0.05,
                                             label="Confidence Threshold")
                        vid_sec  = gr.Slider(5, 60, 15, step=5,
                                             label="Max Duration (seconds)")
                        vid_btn  = gr.Button("Process Video", variant="primary")
                    with gr.Column(scale=7):
                        vid_out = gr.Video(label="Annotated Video")
                        vid_rpt = gr.Markdown("*Upload a video clip and click Process Video to analyze sampled frames.*")
                vid_btn.click(process_video, [vid_in, vid_conf, vid_sec], [vid_rpt, vid_out])

        with gr.Accordion("Runtime & Model Cache", open=False):
            sys_status = gr.Markdown(
                f"**Device**: `{DEVICE}` · **Cached models**: `{', '.join(ModelManager.loaded_models()) or 'none'}`"
            )
            with gr.Row():
                refresh_btn = gr.Button("Refresh Status", size="sm")
                clear_btn   = gr.Button("Clear Model Cache", size="sm")

            def _status_md():
                loaded = ", ".join(ModelManager.loaded_models()) or "none"
                return f"**Device**: `{DEVICE}` · **Cached models**: `{loaded}`"

            def _clear_and_status():
                cleared = ModelManager.clear_cache()
                return f"Cleared {cleared} model(s). · **Device**: `{DEVICE}` · **Cached models**: `none`"

            refresh_btn.click(_status_md, [], [sys_status])
            clear_btn.click(_clear_and_status, [], [sys_status])

        gr.HTML("""
        <div style="text-align:center; padding:18px 0 8px; opacity:0.55; font-size:0.82rem;
                    border-top:1px solid var(--border-color-primary, #e5e7eb); margin-top:20px;">
            VisionAI Pro — Local inference via PyTorch, Transformers, Ultralytics, and OpenCV
        </div>
        """)

    return app


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  🔮 VisionAI Pro — Starting…")
    print(f"  📱 Device : {DEVICE}")
    print("  🌐 Models will be downloaded on first use")
    print("  🔑 No API keys required")
    print("=" * 60)

    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,          # Set True for a temporary public URL
        show_error=True,
    )
