# Textual Inversion Training for Stable Diffusion

> Train lightweight embedding files that teach Stable Diffusion new concepts, subjects, or artistic styles — without modifying the base model.

## Overview

### What is this?

Textual inversion is a technique for personalizing text-to-image models. You provide a small set of example images (5–20) representing a concept — like your pet, a specific person, or an art style — and this workflow trains a tiny embedding file (a few KB) that captures that concept. Once trained, you can use a keyword in your prompts to generate new images featuring the learned concept in any context.

### Why use this?

Stable Diffusion can generate impressive images from text, but it cannot reproduce specific subjects or niche styles from descriptions alone. Without textual inversion, you would need to fine-tune the entire model (expensive, slow, and produces large files) or manually curate prompts that approximate the concept (unreliable). Textual inversion gives you a portable, lightweight, and shareable solution that works with any compatible checkpoint.

### When to use this?

Use this workflow when you want to teach Stable Diffusion a concept it cannot produce from text alone:

**Example use cases:**
- Learning a specific person's likeness for consistent character generation
- Capturing a particular artistic style (e.g., a specific illustrator's technique)
- Teaching a custom object or product design for consistent rendering
- Creating branded visual elements that maintain consistency across generations

**Choose textual inversion when:**
- You have 3–20 training images
- You want a small, portable result (KB, not GB)
- You need compatibility across different checkpoints
- Model weights must remain unchanged

**Consider alternatives when:**
- You need very high fidelity reproduction → use DreamBooth or LoRA
- You want to modify model behavior broadly → use full fine-tuning
- You have hundreds of training images → LoRA will produce better results

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+ (CUDA recommended for practical training speeds)
- 5–20 training images of your target concept
- ~4 GB VRAM for SD 1.x training (CPU training is supported but slow)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-automatic1111-stable-diffusion-webui-textual-inversion-training.git
cd workflow-automatic1111-stable-diffusion-webui-textual-inversion-training
pip install -r requirements.txt
```

### Basic Usage

**1. Prepare your images:**

Place 5–20 images of your concept in a directory. Optionally add `.txt` caption files with the same name as each image.

```bash
# Optional: preprocess and crop images to 512x512
python scripts/preprocess_images.py --input ./raw_images --output ./data/train --size 512 --autocrop
```

**2. Create an embedding:**

```bash
python scripts/create_embedding.py --name "my-concept" --vectors 2
```

**3. Train:**

```bash
python scripts/train.py --config config/default.yaml --data-root ./data/train --name "my-concept"
```

**4. Inspect the result:**

```bash
python scripts/inspect_embedding.py logs/checkpoints/my-concept-5000.pt --verbose
```

---

## Project Structure

```
workflow-automatic1111-stable-diffusion-webui-textual-inversion-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                # Default training hyperparameters
│   └── experiments/
│       ├── style_training.yaml     # Preset for art style training
│       └── subject_training.yaml   # Preset for subject/person training
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py              # Training dataset and dataloader
│   │   ├── transforms.py           # Image augmentation pipeline
│   │   └── autocrop.py             # Intelligent focal-point cropping
│   ├── models/
│   │   ├── __init__.py
│   │   └── embedding.py            # Embedding class and serialization
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py              # Training loop with gradient accumulation
│   │   └── learn_schedule.py       # Piecewise learning rate scheduler
│   └── utils/
│       ├── __init__.py
│       ├── config.py               # YAML config loading and merging
│       └── image_embedding.py      # Base64/steganographic embedding storage
├── scripts/
│   ├── train.py                    # Main training entry point
│   ├── create_embedding.py         # Create a new embedding file
│   ├── inspect_embedding.py        # Inspect embedding metadata and stats
│   └── preprocess_images.py        # Preprocess training images
├── templates/
│   ├── subject.txt                 # Prompt templates for subject training
│   ├── subject_filewords.txt       # Subject templates with per-image captions
│   ├── style.txt                   # Prompt templates for style training
│   └── style_filewords.txt         # Style templates with per-image captions
└── tests/
    ├── __init__.py
    ├── test_embedding.py           # Embedding creation and serialization tests
    └── test_learn_schedule.py      # Learning rate scheduler tests
```

**Why this structure?** This follows standard ML training project conventions: `src/` separates library code from entry points, `config/` externalizes hyperparameters as YAML, `scripts/` provides clear CLI tools for each workflow step, and `templates/` holds the prompt template files that drive training text variation. The `src/` package is further organized by responsibility (data, models, training, utils) matching the workflow's five steps.

---

## Configuration

All training parameters are configured via YAML files. The base configuration (`config/default.yaml`) provides sensible defaults; experiment-specific files override individual values.

```bash
# Use defaults
python scripts/train.py --config config/default.yaml

# Override with experiment preset
python scripts/train.py --config config/default.yaml --experiment config/experiments/style_training.yaml

# Override individual params via CLI
python scripts/train.py --config config/default.yaml --name "my-style" --steps 10000
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `embedding.name` | Token name used in prompts | `my-concept` |
| `embedding.num_vectors_per_token` | Vectors per token (1–4) | `1` |
| `embedding.init_text` | Initialization source token | `*` |
| `dataset.data_root` | Training images directory | `./data/train` |
| `dataset.template_file` | Prompt template file | `templates/subject.txt` |
| `dataset.width` / `dataset.height` | Training resolution | `512` / `512` |
| `dataset.shuffle_tags` | Shuffle comma-separated caption tags | `false` |
| `dataset.tag_drop_out` | Probability of dropping each tag | `0.0` |
| `training.steps` | Total training steps | `5000` |
| `training.batch_size` | Images per batch | `1` |
| `training.gradient_step` | Gradient accumulation steps | `1` |
| `training.learn_rate` | Piecewise LR schedule | `0.005:100, 0.001:1000, 0.0001` |
| `training.clip_grad_mode` | Gradient clipping: disabled/value/norm | `disabled` |
| `checkpointing.save_embedding_every` | Checkpoint interval (steps) | `500` |

### Learning Rate Schedule Format

The learning rate is specified as a comma-separated list of `rate:step` pairs:

```yaml
learn_rate: "0.005:100, 0.001:1000, 0.0001"
```

This means: use 0.005 for the first 100 steps, then 0.001 until step 1000, then 0.0001 for the remainder. The last entry can omit the step count (applies until `training.steps`).

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Create an Embedding

```bash
python scripts/create_embedding.py \
  --name "sks-person" \
  --vectors 2 \
  --init-text "person" \
  --embedding-dim 768
```

- **Token name**: Choose something unique that won't conflict with existing vocabulary (e.g., `sks`, `ohwx`, or a made-up word)
- **Vectors**: 1–2 for simple concepts, 3–4 for complex styles
- **Init text**: Initialize from a semantically related word for faster convergence

#### Step 2: Prepare Training Images

Place images in a directory. For best results:
- Use 5–20 high-quality, varied images
- Include different poses, lighting, and backgrounds
- Crop to the training resolution (or use the preprocessing script)
- Optionally add per-image captions as `.txt` sidecar files

```bash
python scripts/preprocess_images.py \
  --input ./raw_photos \
  --output ./data/train \
  --size 512 \
  --autocrop
```

#### Step 3: Configure Training

Edit `config/default.yaml` or use an experiment preset:

```bash
# For a subject (person, object)
python scripts/train.py --config config/default.yaml \
  --experiment config/experiments/subject_training.yaml

# For an art style
python scripts/train.py --config config/default.yaml \
  --experiment config/experiments/style_training.yaml
```

#### Step 4: Train

```bash
python scripts/train.py \
  --config config/default.yaml \
  --data-root ./data/train \
  --name "sks-person" \
  --steps 5000
```

Monitor training via the loss CSV at `logs/loss.csv`. Checkpoints are saved periodically to `logs/checkpoints/`.

#### Step 5: Evaluate and Use

```bash
# Inspect the trained embedding
python scripts/inspect_embedding.py logs/checkpoints/sks-person-5000.pt --verbose

# Use in AUTOMATIC1111 WebUI:
# 1. Copy the .pt file to your WebUI's embeddings/ directory
# 2. Use "sks-person" as a keyword in your prompts
```

### Resuming Interrupted Training

```bash
python scripts/train.py \
  --config config/default.yaml \
  --resume logs/checkpoints/sks-person-2500.pt \
  --steps 5000
```

### Prompt Templates

Templates control the text context around the embedding token during training. The `[name]` placeholder is replaced with the embedding token, and `[filewords]` with per-image captions:

| Template | Use Case | Example Line |
|----------|----------|-------------|
| `subject.txt` | Subjects without captions | `a photo of a [name]` |
| `subject_filewords.txt` | Subjects with captions | `a photo of a [name], [filewords]` |
| `style.txt` | Art styles without captions | `a painting, art by [name]` |
| `style_filewords.txt` | Art styles with captions | `a painting of [filewords], art by [name]` |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout, standard `logging` for output, and follows PEP 8 conventions.

---

## How It Works

The textual inversion process optimizes a small set of vectors in CLIP's embedding space:

1. **Embedding Creation**: A new token is registered with randomly initialized vectors (or vectors copied from an existing token)
2. **Training Loop**: For each step:
   - Sample a training image and encode it to VAE latent space
   - Construct a prompt using a random template with the embedding token
   - Encode the prompt through CLIP, injecting the learnable embedding vectors
   - Run the UNet forward pass to predict noise
   - Compute MSE loss between predicted and actual noise
   - Backpropagate gradients **only through the embedding vectors** (model frozen)
   - Update vectors via AdamW optimizer
3. **Evaluation**: The trained embedding file is used in prompts to invoke the learned concept

The key insight is that only the embedding vectors are trained — the diffusion model itself is untouched. This makes the result small, portable, and compatible with any checkpoint using the same CLIP architecture.

---

## References

- [AUTOMATIC1111 Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui) — Source implementation
- [An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion](https://arxiv.org/abs/2208.01618) — Original paper by Gal et al.
- [Stable Diffusion WebUI Wiki: Textual Inversion](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Textual-Inversion) — WebUI documentation

---

## License

This project is provided for educational and research purposes. The implementation is based on the AUTOMATIC1111 Stable Diffusion WebUI, licensed under AGPL-3.0.
