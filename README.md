# GradToken: Decoupling tokens with class-aware gradient for visual explanation of Transformer network

Lin Cheng, Yanjie Liang, Yang Lu, and Yiu-ming Cheung · *Neural Networks*, 181 (2025), 106837

[Project page](https://c77lin.github.io/GradToken-Transformer-interpretation-and-visualization/) · [Paper](https://doi.org/10.1016/j.neunet.2024.106837) · [Installation](#installation) · [Run the demo](#quick-start-generate-a-visualization) · [Python API](#python-api) · [Citation](#citation)

**GradToken** explains which image regions contribute to a Vision Transformer (ViT) prediction. This compact PyTorch implementation generates a heatmap for the model’s top prediction or an ImageNet class you choose.

For example, if a photo contains both a cat and a dog, run the demo twice with different target classes to see how the highlighted regions change. Each map is normalized separately, so compare *where* the model looks, not its confidence across classes.

This version covers single-image visualization with ViT-B/16, not the full paper benchmarks. It was adapted from the original code with AI assistance. Please [open an issue](https://github.com/c77lin/GradToken-Transformer-interpretation-and-visualization/issues) if you have questions or find a discrepancy.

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
git clone https://github.com/c77lin/GradToken-Transformer-interpretation-and-visualization.git
cd GradToken-Transformer-interpretation-and-visualization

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

Replace `photo.jpg` with the path to your image. After installation, run this command from the repository directory:

```bash
python demo.py --image "photo.jpg"
```

Open `gradtoken_result.png` in the current directory. It shows the preprocessed image, the heatmap for the top prediction, and the heatmap overlaid on the image.

To explain a specific class, pass its zero-based ImageNet index. Use a different output filename for each class to keep both figures:

```bash
python demo.py --image "photo.jpg" --class-index 243 --output outputs/class-243.png
python demo.py --image "photo.jpg" --class-index 281 --output outputs/class-281.png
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

Both tests check map shape, finite values, and the `[0, 1]` range. The standalone test also checks that changing the target class changes the map.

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
  year    = {2025},
  doi     = {10.1016/j.neunet.2024.106837}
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
