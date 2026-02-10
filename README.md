# SGLang Multimodal Vision-Language Inference

> Run image and video understanding tasks with vision-language models using SGLang's high-performance serving engine.

## Overview

### What is this?

A ready-to-use workflow for performing inference on **vision-language models (VLMs)** — models that understand both images and text. You provide an image (or video) along with a text question, and the model responds with descriptions, answers, or structured data about the visual content.

### Why use this?

Running multimodal inference requires coordinating model loading, image preprocessing, prompt formatting with model-specific tokens, and result extraction. This workflow handles all of that through two clean interfaces:

- **Offline Engine API** — for batch processing without an HTTP server
- **OpenAI-compatible Server API** — for serving via standard HTTP endpoints

Without this workflow, you'd need to manually manage image encoding, chat templates, video frame extraction, and model-specific token formats for each VLM architecture.

### When to use this?

Use this workflow when you need to:

- Ask questions about images (visual QA)
- Generate image captions or descriptions
- Extract text or data from documents/screenshots
- Analyze video content frame-by-frame
- Serve a VLM behind an API for production use

**Example use cases:**
- Image captioning for accessibility or content management
- Visual question answering in customer support
- Document understanding and OCR-augmented extraction
- Video summarization and content moderation

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with sufficient VRAM (16 GB+ for 7B models, 80 GB+ for 72B models)
- NVIDIA drivers with CUDA 12.1+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-sgl-project-sglang-multimodal-vision-language-inference.git
cd workflow-sgl-project-sglang-multimodal-vision-language-inference
pip install -r requirements.txt
```

### Basic Usage

**Option A: Offline Engine (no server needed)**

```bash
python scripts/run_offline_vlm.py --model-path Qwen/Qwen2-VL-7B-Instruct
```

**Option B: Online Server with OpenAI API**

```bash
# Terminal 1: Start the server
python -m sglang.launch_server --model-path Qwen/Qwen2-VL-7B-Instruct --port 30000

# Terminal 2: Run queries
python scripts/run_server_vlm.py --port 30000
```

---

## Project Structure

```
workflow-sgl-project-sglang-multimodal-vision-language-inference/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Default model and sampling configuration
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── vlm_loader.py       # VLM loading and lifecycle management
│   ├── inputs/
│   │   ├── __init__.py
│   │   ├── image_inputs.py     # Image loading, base64 encoding
│   │   └── video_inputs.py     # Video frame extraction, download
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── engine_inference.py # Offline Engine API inference
│   │   └── openai_inference.py # Online OpenAI-compatible API inference
│   └── api/
│       ├── __init__.py
│       └── prompt_builder.py   # Multimodal prompt construction
├── scripts/
│   ├── run_offline_vlm.py      # Entry point: offline batch inference
│   └── run_server_vlm.py       # Entry point: server-based inference
└── tests/
    ├── __init__.py
    └── test_prompt_builder.py  # Unit tests for prompt construction
```

**Why this structure?** This is an inference/serving workflow, so the code is organized around the inference pipeline stages: model loading (`models/`), input preparation (`inputs/`), inference execution (`inference/`), and prompt construction (`api/`). The two entry points in `scripts/` correspond to the two main usage modes (offline vs. online).

---

## Configuration

Edit `config/default.yaml` to customize defaults:

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.model_path` | HuggingFace model ID or local path | `Qwen/Qwen2-VL-7B-Instruct` |
| `model.tp_size` | Tensor parallelism (number of GPUs) | `1` |
| `model.chat_template` | Override chat template (null = auto) | `null` |
| `server.port` | HTTP server port | `30000` |
| `sampling.temperature` | Sampling temperature | `0.7` |
| `sampling.max_new_tokens` | Maximum tokens to generate | `1024` |
| `video.max_frames` | Frames to extract from video | `32` |

### Supported Models

SGLang supports many VLM architectures out of the box:

| Model | HuggingFace ID | Notes |
|-------|---------------|-------|
| Qwen2-VL 7B | `Qwen/Qwen2-VL-7B-Instruct` | Good balance of quality and speed |
| LLaVA-OneVision 72B | `lmms-lab/llava-onevision-qwen2-72b-ov` | High quality, requires 8 GPUs |
| Pixtral 12B | `mistral-community/pixtral-12b` | Mistral-based vision model |
| LLaVA-NeXT 8B | `lmms-lab/llama3-llava-next-8b` | Llama 3 based |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Select and Load a VLM

Choose a model and load it. For large models, increase `--tp-size`:

```bash
# 7B model on 1 GPU
python scripts/run_offline_vlm.py --model-path Qwen/Qwen2-VL-7B-Instruct

# 72B model across 8 GPUs
python scripts/run_offline_vlm.py --model-path lmms-lab/llava-onevision-qwen2-72b-ov --tp-size 8
```

#### 2. Prepare Visual Inputs

Images can be provided as:
- **URLs**: `--image-url https://example.com/photo.jpg`
- **Base64 data URIs**: `data:image/jpeg;base64,...`
- **Local file paths** (via the Python API)

For videos, frames are extracted automatically:
```bash
python scripts/run_server_vlm.py --video-url https://example.com/video.mp4
```

#### 3. Construct Multimodal Prompts

The scripts handle prompt formatting automatically. For custom code, use the `PromptBuilder`:

```python
from src.api.prompt_builder import PromptBuilder

# For the offline Engine API
builder = PromptBuilder(image_token="<image>")
prompt = builder.engine_prompt("What objects are in this image?")

# For the OpenAI server API
messages = PromptBuilder.openai_single_image(
    image_url="https://example.com/photo.jpg",
    text="Describe this image.",
)
```

#### 4. Execute Inference

**Offline (Engine API):**

```python
from src.models import VLMLoader
from src.inference import EngineInference

loader = VLMLoader("Qwen/Qwen2-VL-7B-Instruct")
engine = loader.load()
inferencer = EngineInference(engine)

result = inferencer.generate(
    prompt="What's in this image?\n<image>",
    image_data="https://example.com/photo.jpg",
    sampling_params={"temperature": 0.7, "max_new_tokens": 512},
)
print(result["text"])
loader.shutdown()
```

**Online (OpenAI API):**

```python
from src.inference import OpenAIInference

client = OpenAIInference("http://127.0.0.1:30000/v1")
response = client.image_query(
    image_url="https://example.com/photo.jpg",
    prompt="Describe this image.",
    stream=True,  # optional streaming
)
```

#### 5. Process Results

The output dict contains:
- `text`: The model's text response
- `meta_info`: Token counts and finish reason metadata

### Advanced Options

| Flag | Description |
|------|-------------|
| `--stream` | Enable token-by-token streaming output |
| `--tp-size N` | Use N GPUs with tensor parallelism |
| `--chat-template NAME` | Override the auto-detected chat template |
| `--skip-multi-image` | Skip the multi-image test in server mode |
| `--video-url URL` | Run video analysis (server mode) |

---

## Development

### Running Tests

```bash
python -m pytest tests/ -v
```

### Code Style

The project follows standard Python conventions with type hints on all function signatures. Modules include docstrings describing their purpose.

---

## References

- [SGLang GitHub Repository](https://github.com/sgl-project/sglang)
- [SGLang Documentation](https://docs.sglang.io)
- [OpenAI Vision API Format](https://platform.openai.com/docs/guides/vision)

---

## License

This project follows the licensing of the [SGLang project](https://github.com/sgl-project/sglang) (Apache 2.0).
