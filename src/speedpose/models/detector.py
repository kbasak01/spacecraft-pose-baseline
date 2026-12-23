"""Bounding-box regressor on downscaled full frames."""

from __future__ import annotations

import torch
from torch import Tensor, nn

__all__ = ["BBoxDetector"]

# Centre x, centre y, width and height, normalised to the full frame.
_BOX_DIMENSION = 4


class BBoxDetector(nn.Module):
    """Single-object bounding-box regressor on a timm backbone."""

    def __init__(self, *, backbone: str, pretrained: bool) -> None:
        super().__init__()
        import timm

        self.encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=1,
            num_classes=0,
            global_pool="avg",
        )
        # MobileNetV3 widens its features in a pre-logits conv that `num_features` does not count.
        features = getattr(self.encoder, "head_hidden_size", None) or self.encoder.num_features
        self.head = nn.Linear(int(features), _BOX_DIMENSION)

        with torch.no_grad():
            self.head.bias.zero_()

    def forward(self, images: Tensor) -> tuple[Tensor]:
        """Regress normalised `[x_min, y_min, x_max, y_max]` corners, as a 1-tuple.

        Predicting centre and extent through a sigmoid keeps the corners ordered.
        """
        centre_and_extent = torch.sigmoid(self.head(self.encoder(images)).float())
        centre = centre_and_extent[:, :2]
        half = centre_and_extent[:, 2:] / 2.0
        return (torch.cat([centre - half, centre + half], dim=-1),)
