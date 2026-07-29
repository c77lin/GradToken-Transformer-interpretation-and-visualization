"""Minimal implementation of GradToken (Cheng et al., Neural Networks 2025).

The explainer expects a ViT-like model with:
  * ``model.blocks[*].attn.attention_map``: [B, H, N, N]
  * ``model.blocks[-1].attn.query``: [B, H, N, D], retaining its gradient
  * ``model.blocks[-1].attn.key``: [B, H, N, D]

``model.py`` provides a compatible Vision Transformer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import torch
from torch import Tensor, nn


@dataclass
class GradTokenResult:
    """The final map plus intermediate tensors useful for verification."""

    maps: Tensor
    targets: Tensor
    logits: Tensor
    class_relevance_per_head: Tensor
    propagated_relevance_per_head: Tensor
    lower_attention_average: Tensor


class GradToken:
    """Generate class-selective token relevance maps for Vision Transformers."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.model.eval()

    @staticmethod
    def _normalize(maps: Tensor, eps: float = 1e-8) -> Tensor:
        flat = maps.flatten(1)
        lo = flat.min(dim=1).values[:, None, None]
        hi = flat.max(dim=1).values[:, None, None]
        return (maps - lo) / (hi - lo).clamp_min(eps)

    def explain(
        self,
        images: Tensor,
        targets: Optional[Union[int, Tensor]] = None,
        *,
        normalize: bool = True,
        return_details: bool = False,
    ) -> Union[Tensor, GradTokenResult]:
        """Explain one target class per image.

        Args:
            images: Image batch with shape [B, C, H, W].
            targets: Scalar class id or tensor [B]. ``None`` uses top-1 classes.
            normalize: Min-max normalize each output map to [0, 1].
            return_details: Return intermediates in :class:`GradTokenResult`.
        """
        if images.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W], got {tuple(images.shape)}")

        self.model.zero_grad(set_to_none=True)
        logits = self.model(images, capture_gradtoken=True)

        if targets is None:
            target_tensor = logits.argmax(dim=1)
        elif isinstance(targets, int):
            target_tensor = torch.full(
                (images.shape[0],), targets, device=images.device, dtype=torch.long
            )
        else:
            target_tensor = targets.to(device=images.device, dtype=torch.long)
            if target_tensor.shape != (images.shape[0],):
                raise ValueError("targets must contain exactly one class id per image")

        target_scores = logits.gather(1, target_tensor[:, None]).sum()
        target_scores.backward()

        attentions = [block.attn.attention_map for block in self.model.blocks]
        last_attention = self.model.blocks[-1].attn
        query = last_attention.query
        key = last_attention.key
        if query is None or query.grad is None or key is None:
            raise RuntimeError("The model did not retain the final query/key tensors")
        if any(attn is None for attn in attentions):
            raise RuntimeError("The model did not retain all attention matrices")

        # Paper Eq. (7): class-token component of d y_c / d Q^(B).
        class_query_gradient = query.grad[:, :, 0, :]  # [B, H, D]

        # Paper Eq. (8), the central GradToken innovation:
        # use the class-aware query gradient as a 1x1 convolution kernel over
        # the final-layer spatial key tokens. This is a channel-wise dot product.
        spatial_keys = key[:, :, 1:, :]  # [B, H, S, D]
        class_relevance = torch.einsum(
            "bhd,bhsd->bhs", class_query_gradient, spatial_keys
        )

        # Paper Eq. (14): average heads and lower layers. The published equation
        # divides by B*H even though only layers 1..B-1 are summed.
        lower = torch.stack([attn for attn in attentions[:-1]], dim=0)
        num_encoder_blocks = len(attentions)
        lower_attention_average = lower.sum(dim=(0, 2)) / (
            num_encoder_blocks * lower.shape[2]
        )  # [B, N, N]

        # Paper Eq. (16): propagate final-layer relevance through the spatial
        # token-to-token submatrix of lower-layer attention.
        spatial_affinity = lower_attention_average[:, 1:, 1:]
        propagated = torch.einsum("bij,bhj->bhi", spatial_affinity, class_relevance)

        # Paper Eq. (18): discard negative evidence per head, then average heads.
        integrated = propagated.relu().mean(dim=1)  # [B, S]
        side = int(integrated.shape[-1] ** 0.5)
        if side * side != integrated.shape[-1]:
            raise ValueError("Spatial token count is not a square grid")
        maps = integrated.reshape(images.shape[0], side, side)
        if normalize:
            maps = self._normalize(maps)

        if return_details:
            return GradTokenResult(
                maps=maps.detach(),
                targets=target_tensor.detach(),
                logits=logits.detach(),
                class_relevance_per_head=class_relevance.detach(),
                propagated_relevance_per_head=propagated.detach(),
                lower_attention_average=lower_attention_average.detach(),
            )
        return maps.detach()
