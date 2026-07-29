"""GradToken core extracted from the author's modified baseline repository.

Source mapping:
  C:/Previous/Transformer-Explainability2024/baselines/ViT/
  ViT_explanation_generator.py
    - qkv hooks: lines 60-70
    - grad_token: lines 383-515

This version keeps the author's computation but removes fixed CUDA, 12-head,
197-token, and 14x14 assumptions.
"""

from __future__ import annotations

from typing import Optional, Union

import torch
from torch import Tensor, nn


class GradTokenFromBaseline:
    """Run the author's GradToken algorithm on its ViT baseline model."""

    def __init__(self, model: nn.Module) -> None:
        if not hasattr(model, "blocks") or not model.blocks:
            raise TypeError("Expected the baseline ViT model with model.blocks")
        self.model = model.eval()
        self._qkv_output: Optional[Tensor] = None
        qkv_layer = self.model.blocks[-1].attn.qkv
        self._hook = qkv_layer.register_forward_hook(self._capture_qkv)

    def _capture_qkv(
        self, module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
    ) -> None:
        del module, inputs
        output.retain_grad()
        self._qkv_output = output

    def close(self) -> None:
        """Remove the forward hook when this explainer is no longer needed."""
        self._hook.remove()

    @staticmethod
    def _normalize(maps: Tensor, eps: float = 1e-6) -> Tensor:
        lo = maps.amin(dim=(-2, -1), keepdim=True)
        hi = maps.amax(dim=(-2, -1), keepdim=True)
        return (maps - lo) / (hi - lo + eps)

    def grad_token(
        self,
        images: Tensor,
        index: Optional[Union[int, Tensor]] = None,
        *,
        flag_roll: bool = True,
        start_layer: int = 0,
        end_layer: Optional[int] = None,
    ) -> Tensor:
        """Return one normalized patch-grid relevance map per input image.

        ``flag_roll=True`` with all blocks except the last corresponds to the
        final Average + Matrix Multiplication variant used in the paper.
        """
        self._qkv_output = None
        output = self.model(images, register_hook=True)
        if index is None:
            targets = output.argmax(dim=1)
        elif isinstance(index, int):
            targets = torch.full(
                (output.shape[0],), index, dtype=torch.long, device=output.device
            )
        else:
            targets = index.to(device=output.device, dtype=torch.long)
        if targets.shape != (output.shape[0],):
            raise ValueError("index must provide one target class per image")

        one_hot = torch.zeros_like(output)
        one_hot[torch.arange(output.shape[0], device=output.device), targets] = 1
        self.model.zero_grad(set_to_none=True)
        output.backward(one_hot)

        if self._qkv_output is None or self._qkv_output.grad is None:
            raise RuntimeError("Failed to capture the final qkv activation/gradient")
        qkv = self._qkv_output
        qkv_grad = qkv.grad
        heads = self.model.blocks[-1].attn.num_heads
        batch, tokens, three_channels = qkv.shape
        head_dim = three_channels // (3 * heads)
        qkv = qkv.reshape(batch, tokens, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
        qkv_grad = qkv_grad.reshape(
            batch, tokens, 3, heads, head_dim
        ).permute(2, 0, 3, 1, 4)
        _, key, _ = qkv.unbind(dim=0)
        grad_query, _, _ = qkv_grad.unbind(dim=0)

        # Author source line 416 / paper Eq. (8).
        relevance = grad_query.matmul(key.transpose(-2, -1))

        if flag_roll:
            if end_layer is None:
                end_layer = len(self.model.blocks) - 2
            if not 0 <= start_layer <= end_layer < len(self.model.blocks):
                raise ValueError("Invalid attention propagation layer range")
            attention_sum = torch.zeros(
                batch, 1, tokens, tokens, device=images.device, dtype=output.dtype
            )
            for block in self.model.blocks[start_layer : end_layer + 1]:
                attention_sum += block.attn.attention_map.mean(
                    dim=1, keepdim=True
                ).detach()

            # Author source line 447. Written this way to preserve its exact
            # multiplication orientation: (A @ M^T)^T.
            relevance = (
                attention_sum.matmul(relevance.transpose(-2, -1))
            ).transpose(-2, -1)

        # Author source line 499: ReLU per head, head average, class row,
        # discard the class-token column.
        relevance = relevance.relu().mean(dim=1)[:, 0, 1:]
        side = int(relevance.shape[-1] ** 0.5)
        if side * side != relevance.shape[-1]:
            raise ValueError("Spatial token count is not a square grid")
        maps = relevance.reshape(batch, side, side).clamp_min(0)
        return self._normalize(maps).detach()
