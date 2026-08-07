# GradToken: Transformer Interpretation and Visualization
**Note: this compact version is uploaded by AI base on my original version, since I am too busy recently with other projects. Please let me if you have any questions. 

A compact, research-oriented implementation of **GradToken**, a class-aware method for explaining Vision Transformer (ViT) predictions.

GradToken uses the gradient of a target class with respect to the final-layer class-token query, then compares that class-aware gradient with the spatial key tokens. The resulting relevance scores are propagated through lower-layer attention to produce a class-selective heatmap.

This repository is an **unofficial minimal implementation** intended for learning, inspection, and single-image visualization. It includes a self-contained ViT-B/16 implementation, a reusable GradToken explainer, a command-line demo, and CPU-friendly smoke tests.

## Features

- Generates class-specific relevance maps for Vision Transformers.
- Supports either a user-selected class or the model's top-1 prediction.
- Runs on CPU or CUDA.
- Automatically downloads public ViT-B/16 ImageNet weights when requested.
- Includes a standalone implementation and an adapter for the original baseline structure.
- Avoids the hard-coded layer, head, token-count, grid-size, and CUDA assumptions found in the original experimental code.

## Repository structure

- `gradtoken.py` — standalone GradToken explainer.
- `model.py` — compact ViT implementation instrumented to retain attention, query, and key tensors.
- `author_core.py` — GradToken computation adapted from the modified baseline structure.
- `demo.py` — command-line visualization for one image.
- `tests/test_smoke.py` — small CPU tests for shape, range, backpropagation, and class selectivity.
- `requirements.txt` — minimal Python dependencies.

## Installation

Python 3.10 or 3.11 is recommended.

```bash
git clone https://github.com/c77lin/Transformer-interpretation-and-visualization.git
cd Transformer-interpretation-and-visualization

python -m venv .venv
```

Activate the environment:

```bash
# Linux or macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

For GPU acceleration, install the PyTorch build that matches your CUDA version before installing the remaining dependencies. See the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Quick start: generate a visualization

Run GradToken on an image and explain a specific ImageNet class:

```bash
python demo.py \
  --image path/to/image.jpg \
  --class-index 243 \
  --output outputs/gradtoken.png
```

The output figure contains:

1. the preprocessed input image;
2. the GradToken relevance heatmap;
3. the heatmap overlaid on the image.

`--class-index` is a zero-based ImageNet class index. If it is omitted, the script explains the model's top-1 prediction:

```bash
python demo.py --image path/to/image.jpg
```

Select a device explicitly when needed:

```bash
python demo.py --image path/to/image.jpg --device cpu
python demo.py --image path/to/image.jpg --device cuda
```

The first pretrained run downloads public ViT-B/16 ImageNet weights through `torch.hub`. To test the program without downloading weights, use:

```bash
python demo.py --image path/to/image.jpg --random-weights
```

> Random weights are useful only for checking that the pipeline runs. Their heatmaps have no semantic interpretation value.

## Python API

```python
import torch

from gradtoken import GradToken
from model import vit_base_patch16_224


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = vit_base_patch16_224(pretrained=True).to(device).eval()

# Replace this tensor with a correctly preprocessed image batch.
images = torch.randn(1, 3, 224, 224, device=device)

# Explain ImageNet class 243. Use targets=None for the top-1 class.
maps = GradToken(model).explain(images, targets=243)
print(maps.shape)  # torch.Size([1, 14, 14])
```

For the provided pretrained ViT-B/16 model, preprocess images as follows:

- resize the shorter side to 256 pixels;
- center-crop to `224 × 224`;
- convert pixel values to floating point in `[0, 1]`;
- normalize with `mean=(0.5, 0.5, 0.5)` and `std=(0.5, 0.5, 0.5)`.

`demo.py` implements this complete preprocessing pipeline.

To inspect intermediate values, request a `GradTokenResult`:

```python
result = GradToken(model).explain(
    images,
    targets=243,
    return_details=True,
)

print(result.maps.shape)
print(result.class_relevance_per_head.shape)
print(result.propagated_relevance_per_head.shape)
```

## Using another ViT-like model

`GradToken` expects the wrapped model to expose:

- `model.blocks[*].attn.attention_map` with shape `[batch, heads, tokens, tokens]`;
- `model.blocks[-1].attn.query` with shape `[batch, heads, tokens, channels]` and retained gradients;
- `model.blocks[-1].attn.key` with shape `[batch, heads, tokens, channels]`;
- a forward call compatible with `model(images, capture_gradtoken=True)`.

The included `model.py` satisfies this interface. Other ViT implementations require a small adapter or hooks that retain the same tensors.

## Method overview

For a target class score `y_c`, GradToken takes the gradient of that score with respect to the final-layer class-token query:

```python
class_query_gradient = query.grad[:, :, 0, :]
```

It then computes the channel-wise similarity between the class-aware gradient and every spatial key token:

```python
spatial_keys = key[:, :, 1:, :]
class_relevance = torch.einsum(
    "bhd,bhsd->bhs",
    class_query_gradient,
    spatial_keys,
)
```

The implementation then:

1. aggregates lower-layer attention;
2. propagates the final-layer relevance through the spatial attention matrix;
3. removes negative evidence per head with ReLU;
4. averages across heads;
5. reshapes and normalizes the result into a spatial heatmap.

## Tests

The smoke tests use a small randomly initialized ViT and do not download pretrained weights or datasets:

```bash
python -m pytest -q
```

They verify output shapes, finite values, normalization to `[0, 1]`, class selectivity, and consistency between the standalone and baseline-adapter implementations.

## Scope and limitations

This repository reproduces the core GradToken explanation calculation and the single-image visualization workflow. It does **not** reproduce the complete experimental tables from the paper.

A full benchmark reproduction additionally requires the original datasets, sample splits, evaluation thresholds, and metrics such as pixel accuracy, mAP, mIoU, and positive/negative perturbation AUC.

The implementation currently focuses on visual explanations for ViT classifiers. It does not include the paper's complete BERT/ERASER experimental pipeline.

## Citation

If you use this implementation, please cite both GradToken and the Transformer explainability baseline:

```bibtex
@article{cheng2025gradtoken,
  title   = {GradToken: Decoupling tokens with class-aware gradient for visual explanation of Transformer network},
  author  = {Cheng, Lin and Liang, Yanjie and Lu, Yang and Cheung, Yiu-ming},
  journal = {Neural Networks},
  volume  = {181},
  pages   = {106837},
  year    = {2025}
}

@inproceedings{chefer2021transformer,
  title     = {Transformer Interpretability Beyond Attention Visualization},
  author    = {Chefer, Hila and Gur, Shir and Wolf, Lior},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages     = {782--791},
  year      = {2021}
}
```

## License

This repository follows the MIT License inherited from the Transformer-Explainability baseline. See [`LICENSE`](LICENSE) for details.
