
<div align="center">

# 🔮 VisionAI Pro

### Comprehensive Computer Vision & AI Analysis Platform

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Gradio](https://img.shields.io/badge/Gradio-4.0+-F97316?style=for-the-badge&logo=gradio&logoColor=white)](https://gradio.app)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![HuggingFace](https://img.shields.io/badge/🤗_Models-Open_Source-FFD21E?style=for-the-badge)](https://huggingface.co)

---


[Features](#-features) · [Quick Start](#-quick-start) · [Architecture](#-architecture) · [Concepts Covered](#-concepts-covered) · [Deployment](#-deployment)

</div>

---

## ✨ Features

### 🎯 1. Real-Time Object Detection (YOLOv8)
- Detect and locate 80+ object classes in images
- Adjustable confidence threshold with bounding-box visualisation
- Uses YOLOv8-nano for fast inference
- **Concepts**: YOLO, CNNs, Loss Functions (CIoU+BCE+DFL), NMS, Transfer Learning

### 🎨 2. Semantic Segmentation (Segformer)
- Pixel-level scene understanding with 150 ADE20K classes
- Colour-coded segmentation maps + transparent overlays
- Hierarchical Transformer encoder with MLP decoder
- **Concepts**: Semantic Segmentation, U-Net (Encoder-Decoder), Skip Connections, Bilinear Upsampling

### 👁️ 3. Real-Time Vision Assistant
- Face detection using Haar cascades
- Emotion recognition via CNN classifier
- Scene statistics: brightness, contrast, edge density
- **Concepts**: Face Detection, Emotion Recognition, Image Processing, Classification

### 🔗 4. CLIP Vision-Language Analysis
- Zero-shot image classification with custom labels
- Image-text cosine similarity measurement
- No fine-tuning required for any target domain
- **Concepts**: CLIP, Cross-Attention, Contrastive Loss, Zero-shot, Prompt Engineering, VLM

### 🏷️ 5. ViT Image Classification
- 1000-class ImageNet classification via Vision Transformer
- Self-attention over 16×16 image patches
- **Concepts**: Vision Transformer, Self-Attention, Multi-Head Attention, Position Embeddings, [CLS] Token

### 📊 6. Traditional ML Pipeline
- CNN feature extraction → PCA → classifier comparison
- Logistic Regression, SVM (RBF + Linear), Decision Tree, Random Forest
- Bias-Variance trade-off analysis per classifier
- **Concepts**: Logistic/Linear Regression, SVM, Decision Trees, Random Forests, PCA, Cross-Validation, Overfitting/Underfitting

### 🧪 7. Custom Neural Network Demo
- Build a CNN from scratch with Conv, BatchNorm, Dropout, ReLU
- Live backpropagation training loop with gradient tracking
- Activation function reference table
- **Concepts**: Perceptron, Neural Networks, CNNs, Backpropagation, Loss Functions, Activation Functions, Regularisation, Dropout, Batch Normalisation

### 📝 8. NLP & Text Analysis
- Auto-generate image descriptions using CLIP
- N-gram analysis (unigram, bigram, trigram)
- Word embeddings via CLIP text encoder + similarity matrix
- **Concepts**: Word Embeddings, N-gram Models, Context Capturing, Cosine Similarity, Tokenisation

### 🤖 9. Multi-Agent AI System
- 4 specialised agents: Detection, Segmentation, Classification, Vision-Language
- Full ReAct loop: Observe → Think → Act → Reflect
- RAG-style knowledge retrieval and synthesis
- Cross-agent improvement loop
- **Concepts**: Multi-Agent Systems, Single Agent Framework, ReAct, Chain of Thought, Tool Use, Function Calling, RAG, Improvement Loops, Agentic Workflows

### 🎬 10. Video Understanding
- Frame-by-frame YOLO detection on uploaded videos
- Temporal object frequency analysis
- **Concepts**: Video Understanding, Temporal Analysis

---

## 🖼️ Sample Output

**YOLOv8 object detection** — bounding boxes with class labels and confidence scores, rendered live next to the uploaded image:

![Detection sample 1](screenshots/detection-sample-1.png)

The results panel also reports the inference device, confidence threshold, and a per-detection table with class, confidence, and bounding-box coordinates:

![Detection sample 2](screenshots/detection-sample-2.png)

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)
- ~2 GB free disk space (for model weights, downloaded on first use)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/visionai-pro.git
cd visionai-pro

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the guided Streamlit interface
streamlit run streamlit_app.py
```

The guided interface opens in your browser. Models are downloaded automatically on first use.
To launch the Gradio interface instead, run `python app.py`.

### Quick Launch (one command)

```bash
pip install -r requirements.txt && streamlit run streamlit_app.py
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    🔮 VisionAI Pro                       │
│          Streamlit UI / Gradio Web Interface              │
│  ┌──────┬──────┬──────┬──────┬──────┬──────┬──────┐    │
│  │ YOLO │ Seg  │ Face │ CLIP │ ViT  │  ML  │Agent │    │
│  │  Det │ment  │Emot. │ VLM  │Class │Pipe. │Multi │    │
│  └──┬───┴──┬───┴──┬───┴──┬───┴──┬───┴──┬───┴──┬───┘    │
│     │      │      │      │      │      │      │         │
│  ┌──▼──────▼──────▼──────▼──────▼──────▼──────▼───┐     │
│  │            ModelManager (Lazy Loading)           │     │
│  │  YOLOv8 │ Segformer │ CLIP │ ViT │ ResNet │ FER│     │
│  └─────────────────────────────────────────────────┘     │
│                         │                                │
│  ┌─────────────────────────────────────────────────┐     │
│  │          PyTorch + Transformers + OpenCV         │     │
│  └─────────────────────────────────────────────────┘     │
└─────────────────────────────────────────────────────────┘
```

### Project Structure

```
visionai-pro/
├── .streamlit/
│   └── config.toml      # Streamlit theme
├── app.py               # Model, inference, and Gradio functions
├── streamlit_app.py     # Guided Streamlit interface
├── styles.css           # Streamlit UI styles
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── .gitignore           # Git ignore rules
```

### Model Details

| Model | Task | Parameters | Source |
|-------|------|-----------|--------|
| YOLOv8-nano | Object Detection | 3.2 M | Ultralytics |
| Segformer-B0 | Semantic Segmentation | 3.7 M | NVIDIA / HuggingFace |
| CLIP ViT-B/32 | Vision-Language | 151 M | OpenAI / HuggingFace |
| ViT-B/16-224 | Image Classification | 86 M | Google / HuggingFace |
| ResNet-18 | Feature Extraction | 11 M | torchvision |
| FER CNN | Emotion Recognition | ~5 M | HuggingFace |

All models are **open-source** and downloaded from HuggingFace Hub or Ultralytics — **no API keys** required.

---

## 📚 Concepts Covered

This project demonstrates **35+ AI/ML concepts** across 7 categories:

### Computer Vision
| Concept | Where in Code |
|---------|--------------|
| Object Detection | `detect_objects()` — YOLOv8 |
| Image Segmentation | `segment_image()` — Segformer |
| Image Classification | `vit_classify()` — ViT |
| Face Detection | `vision_assistant()` — Haar cascade |
| Video Understanding | `process_video()` — frame analysis |

### Deep Learning Fundamentals
| Concept | Where in Code |
|---------|--------------|
| CNNs | `VisionCNN` class, YOLO backbone |
| Perceptron / Neural Networks | `VisionCNN` FC layers |
| Backpropagation | `nn_demo()` — `loss.backward()` |
| Loss Functions | CrossEntropyLoss, CIoU, BCE |
| Activation Functions | ReLU, Sigmoid, Tanh, GELU, SiLU |
| Batch Normalisation | `nn.BatchNorm2d` in VisionCNN |
| Dropout | `nn.Dropout` / `nn.Dropout2d` |
| Regularisation | L2 weight decay in Adam optimiser |
| Overfitting / Underfitting | ML pipeline bias-variance analysis |

### Transformers & Attention
| Concept | Where in Code |
|---------|--------------|
| Self-Attention | ViT patch-to-patch attention |
| Cross-Attention | CLIP image-text alignment |
| Multi-Head Attention | ViT encoder layers |
| Vision Transformer (ViT) | `vit_classify()` |
| Position Embeddings | ViT spatial encoding |

### Vision-Language Models
| Concept | Where in Code |
|---------|--------------|
| CLIP | `clip_analyze()` |
| Zero-shot Classification | CLIP with custom labels |
| Few-shot Prompts | CLIP agent category prompts |
| Prompt Engineering | Label design in CLIP & agents |
| Contrastive Learning | CLIP's InfoNCE training |

### Traditional ML
| Concept | Where in Code |
|---------|--------------|
| Logistic Regression | `ml_pipeline()` |
| Linear Regression | `ml_pipeline()` |
| SVM (RBF + Linear) | `ml_pipeline()` |
| Decision Trees | `ml_pipeline()` |
| Random Forests | `ml_pipeline()` |
| Cross-Validation | 5-fold CV in `ml_pipeline()` |
| PCA | Dimensionality reduction |
| Bias-Variance Trade-off | Classifier diagnosis |

### NLP & Language
| Concept | Where in Code |
|---------|--------------|
| Word Embeddings | CLIP text encoder → 512-d vectors |
| N-gram Models | `nlp_analysis()` uni/bi/trigrams |
| Context Capturing | Cosine similarity between embeddings |
| Tokenisation | Word-level splitting |

### Modern AI / Agentic Systems
| Concept | Where in Code |
|---------|--------------|
| Single Agent Framework | `BaseAgent` class |
| Multi-Agent System | `Orchestrator` + 4 agents |
| ReAct Pattern | Observe → Think → Act → Reflect |
| Chain of Thought | Step-by-step reasoning traces |
| Tool Use / Function Calling | Agents call ML models as tools |
| RAG | Knowledge retrieval + synthesis |
| Improvement Loops | Cross-agent validation |
| Transfer Learning | All pretrained model usage |
| Agentic Workflows | Multi-phase orchestration |
| API Endpoints | Gradio auto-generates REST APIs |

---

## 🌐 Deployment

### Option 1: Local (Recommended for Development)

```bash
python app.py
# Opens at http://localhost:7860
```

### Option 2: Temporary Public URL

```python
# In app.py, change the launch line to:
app.launch(share=True)  # Generates a public Gradio link (72h)
```

### Option 3: Hugging Face Spaces (Free Permanent Hosting)

1. Create a [Hugging Face](https://huggingface.co) account
2. Create a new Space → select **Gradio** as the SDK
3. Upload `app.py` and `requirements.txt`
4. The Space will auto-build and deploy

```yaml
# Optional: Create a README.md in the Space with this header
---
title: VisionAI Pro
emoji: 🔮
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: true
---
```

### Option 4: Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
EXPOSE 7860
CMD ["python", "app.py"]
```

```bash
docker build -t visionai-pro .
docker run -p 7860:7860 visionai-pro
```

---

## 🛠️ Technology Stack

| Layer | Technology |
|-------|-----------|
| Deep Learning | PyTorch, torchvision |
| Models | HuggingFace Transformers, Ultralytics |
| Computer Vision | OpenCV |
| Traditional ML | scikit-learn |
| Web UI + API | Gradio |
| Image Processing | Pillow, NumPy |

---

## 📋 Requirements

| Requirement | Minimum |
|------------|---------|
| Python | 3.9+ |
| RAM | 4 GB (8 GB recommended) |
| Disk | ~2 GB (model downloads) |
| GPU | Optional (supports CUDA, Apple Silicon MPS, or CPU) |

---

## 📝 API Reference

Gradio automatically creates REST API endpoints for every function. After launching, visit:

```
http://localhost:7860/?view=api
```

Available endpoints:

| Endpoint | Function | Input | Output |
|----------|----------|-------|--------|
| `/api/detect_objects` | Object Detection | Image, float | Image, string |
| `/api/segment_image` | Segmentation | Image | Image, Image, string |
| `/api/vision_assistant` | Face + Emotion | Image | Image, string |
| `/api/clip_analyze` | CLIP Analysis | Image, string, string | string ×3 |
| `/api/vit_classify` | ViT Classification | Image | string ×2 |
| `/api/ml_pipeline` | ML Comparison | Image | string |
| `/api/nn_demo` | Neural Net Demo | Image | string |
| `/api/nlp_analysis` | NLP Analysis | Image, string | string |
| `/api/run_multi_agent` | Multi-Agent | Image | string |
| `/api/process_video` | Video Analysis | Video, float, int | string, Video |

---

## 🧪 Running Tests

```bash
python -m unittest discover -s tests -v
```

Covers image normalisation (`_to_rgb`, `_to_pil`), `ModelManager` cache helpers, `VisionCNN` forward/backward passes, `nn_demo`, `Orchestrator` fault tolerance, video input validation, and Streamlit runtime detection.

---

## ☁️ Streamlit Cloud Deployment

Both `streamlit_app.py` (recommended) and `app.py` (auto-detects Streamlit runtime) work as the **Main file path** on Streamlit Community Cloud. `packages.txt` and `requirements.txt` include `libgl1`, `libglib2.0-0`, and `opencv-python-headless` for headless Linux containers.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ using PyTorch · Transformers · Ultralytics · OpenCV · Gradio**

*All models run locally — no external API keys required*

</div>
