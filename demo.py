"""Run GradToken on one image and save a heatmap/overlay."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.transforms import v2

from gradtoken import GradToken
from model import vit_base_patch16_224


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--class-index", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("gradtoken_result.png"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--random-weights",
        action="store_true",
        help="Smoke-test only; useful when pretrained weights cannot be downloaded.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    image = Image.open(args.image).convert("RGB")
    transform = v2.Compose(
        [
            v2.Resize(256, interpolation=v2.InterpolationMode.BICUBIC),
            v2.CenterCrop(224),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    tensor = transform(image).unsqueeze(0).to(device)
    model = vit_base_patch16_224(pretrained=not args.random_weights).to(device).eval()
    result = GradToken(model).explain(
        tensor, targets=args.class_index, return_details=True
    )
    heatmap = torch.nn.functional.interpolate(
        result.maps[:, None], size=(224, 224), mode="bilinear", align_corners=False
    )[0, 0].cpu().numpy()

    shown = v2.CenterCrop(224)(v2.Resize(256)(image))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(shown)
    axes[0].set_title("Input")
    axes[1].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title(f"GradToken, class {int(result.targets[0])}")
    axes[2].imshow(shown)
    axes[2].imshow(heatmap, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    axes[2].set_title("Overlay")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
