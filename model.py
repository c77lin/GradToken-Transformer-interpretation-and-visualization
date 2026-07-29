"""A compact ViT implementation instrumented for GradToken.

The architecture and parameter names follow the ViT baseline in
``Transformer-Explainability/baselines/ViT/ViT_new.py``.
"""

from __future__ import annotations

from functools import partial
from typing import Optional

import torch
from torch import Tensor, nn


VIT_BASE_URL = (
    "https://github.com/rwightman/pytorch-image-models/releases/download/"
    "v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth"
)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.attention_map: Optional[Tensor] = None
        self.query: Optional[Tensor] = None
        self.key: Optional[Tensor] = None

    def forward(self, x: Tensor, *, capture_qk: bool = False) -> Tensor:
        batch, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(
            batch, tokens, 3, self.num_heads, self.head_dim
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(dim=0)

        attention = (q @ k.transpose(-2, -1) * self.scale).softmax(dim=-1)
        self.attention_map = attention.detach()

        if capture_qk:
            q.retain_grad()
            self.query = q
            self.key = k
        else:
            self.query = None
            self.key = None

        x = (attention @ v).transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj(x)


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        norm = partial(nn.LayerNorm, eps=1e-6)
        self.norm1 = norm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = norm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x: Tensor, *, capture_qk: bool = False) -> Tensor:
        x = x + self.attn(self.norm1(x), capture_qk=capture_qk)
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(
        self, image_size: int, patch_size: int, in_channels: int, embed_dim: int
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"Expected {self.image_size}x{self.image_size}, got {x.shape[-2:]}"
            )
        return self.proj(x).flatten(2).transpose(1, 2)


class VisionTransformer(nn.Module):
    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        num_classes: int = 1000,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed(
            image_size, patch_size, in_channels, embed_dim
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.patch_embed.num_patches + 1, embed_dim)
        )
        self.pos_drop = nn.Dropout(0.0)
        self.blocks = nn.ModuleList(
            [Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, num_classes)
        self._initialize()

    def _initialize(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: Tensor, capture_gradtoken: bool = False) -> Tensor:
        x = self.patch_embed(x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = self.pos_drop(torch.cat((cls, x), dim=1) + self.pos_embed)
        for index, block in enumerate(self.blocks):
            capture_qk = capture_gradtoken and index == len(self.blocks) - 1
            x = block(x, capture_qk=capture_qk)
        return self.head(self.norm(x)[:, 0])


def _unwrap_state_dict(checkpoint: object) -> dict[str, Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError("Expected a state-dict checkpoint")
    for key in ("model", "state_dict"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            checkpoint = checkpoint[key]
    return {str(k).removeprefix("module."): v for k, v in checkpoint.items()}


def vit_base_patch16_224(
    *, pretrained: bool = False, progress: bool = True
) -> VisionTransformer:
    """Build the paper's ViT-B/16 backbone and optionally load public weights."""
    model = VisionTransformer()
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            VIT_BASE_URL, map_location="cpu", progress=progress
        )
        state_dict = _unwrap_state_dict(checkpoint)
        patch_weight = state_dict.get("patch_embed.proj.weight")
        if patch_weight is not None and patch_weight.ndim == 2:
            state_dict["patch_embed.proj.weight"] = patch_weight.reshape(
                768, 3, 16, 16
            )
        incompatible = model.load_state_dict(state_dict, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"Incompatible checkpoint: {incompatible}")
    return model
