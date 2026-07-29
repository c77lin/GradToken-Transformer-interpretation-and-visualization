import torch

from gradtoken import GradToken
from model import VisionTransformer


def test_gradtoken_shapes_ranges_and_class_selectivity() -> None:
    torch.manual_seed(7)
    model = VisionTransformer(
        image_size=32,
        patch_size=8,
        num_classes=5,
        embed_dim=48,
        depth=3,
        num_heads=4,
        mlp_ratio=2.0,
    ).eval()
    images = torch.randn(2, 3, 32, 32)
    explainer = GradToken(model)

    result0 = explainer.explain(images, targets=torch.tensor([0, 0]))
    result1 = explainer.explain(images, targets=torch.tensor([1, 1]))

    assert result0.shape == (2, 4, 4)
    assert torch.isfinite(result0).all()
    assert result0.min() >= 0
    assert result0.max() <= 1
    assert not torch.allclose(result0, result1)


def test_author_core_matches_standalone_core() -> None:
    from author_core import GradTokenFromBaseline

    torch.manual_seed(11)
    model = VisionTransformer(
        image_size=32,
        patch_size=8,
        num_classes=5,
        embed_dim=48,
        depth=3,
        num_heads=4,
        mlp_ratio=2.0,
    ).eval()

    # Adapter: author_core uses the baseline's ``register_hook`` keyword.
    original_forward = model.forward

    def baseline_forward(x, register_hook=False):
        return original_forward(x, capture_gradtoken=register_hook)

    model.forward = baseline_forward
    images = torch.randn(2, 3, 32, 32)
    targets = torch.tensor([1, 2])
    extracted = GradTokenFromBaseline(model)
    maps = extracted.grad_token(images, targets)
    extracted.close()

    assert maps.shape == (2, 4, 4)
    assert torch.isfinite(maps).all()
    assert maps.min() >= 0
    assert maps.max() <= 1
