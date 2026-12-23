"""Direct pose regression, the ablation against keypoints and PnP."""

from __future__ import annotations

import torch
from torch import Tensor, nn

__all__ = ["DirectPoseNet", "geodesic_quaternion_loss"]

# Four quaternion components and three translation components.
_POSE_DIMENSION = 7


class DirectPoseNet(nn.Module):
    """Backbone with a linear head for a unit quaternion and a translation in metres."""

    def __init__(
        self,
        *,
        backbone: str,
        pretrained: bool,
        pooling: str,
        quaternion_order: str = "scalar_first",
    ) -> None:
        super().__init__()
        import timm

        if quaternion_order != "scalar_first":
            raise ValueError(
                f"DirectPoseNet emits scalar_first quaternions, got quaternion_order "
                f"{quaternion_order!r}"
            )
        self.quaternion_order = quaternion_order

        self.encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=1,
            num_classes=0,
            global_pool=pooling,
        )
        self.head = nn.Linear(int(self.encoder.num_features), _POSE_DIMENSION)

        # Start at the identity rotation.
        with torch.no_grad():
            self.head.bias.zero_()
            self.head.bias[0] = 1.0

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Return `(quaternion, translation)`, (B, 4) scalar-first and (B, 3)."""
        pose = self.head(self.encoder(images)).float()
        quaternion = torch.nn.functional.normalize(pose[:, :4], dim=-1, eps=1e-8)
        translation = pose[:, 4:]
        return quaternion, translation


def geodesic_quaternion_loss(pred: Tensor, target: Tensor, *, eps: float) -> Tensor:
    """Geodesic rotation loss `2 * arccos(|<q_pred, q_target>|)`, per sample.

    The clamp by `eps` keeps the gradient finite: arccos has an infinite derivative at 1.
    """
    if pred.ndim != 2 or pred.shape[-1] != 4:
        raise ValueError(f"pred must be (B, 4), got {tuple(pred.shape)}")
    if target.shape != pred.shape:
        raise ValueError(f"target shape {tuple(target.shape)} does not match {tuple(pred.shape)}")
    if not 0.0 < eps < 1.0:
        raise ValueError(f"eps must be in (0, 1), got {eps}")

    pred = torch.nn.functional.normalize(pred.float(), dim=-1, eps=1e-8)
    target = torch.nn.functional.normalize(target.float(), dim=-1, eps=1e-8)

    dot = (pred * target).sum(dim=-1).abs()
    return 2.0 * torch.arccos(dot.clamp(-1.0 + eps, 1.0 - eps))
