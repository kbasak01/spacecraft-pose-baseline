"""Two-pass soft-argmax that turns heatmaps into sub-pixel coordinates.

The first pass locates the peak with a centroid of `relu(h) ** locate_exponent`. The second takes a
centroid of `relu(h) ** refine_exponent` inside a Gaussian window around it. A plain whole-map
centroid is dominated by background noise and biased near the borders. The graph has no ArgMax,
TopK or NonZero, so it exports to TensorRT as is.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

__all__ = ["SoftArgmax2d"]


class SoftArgmax2d(nn.Module):
    """Heatmaps to coordinates in heatmap pixels, with the peak activation as confidence."""

    def __init__(
        self,
        *,
        locate_exponent: float,
        refine_exponent: float,
        window_sigma: float,
        normalised_coords: bool,
    ) -> None:
        super().__init__()
        if locate_exponent <= 0.0 or refine_exponent <= 0.0:
            raise ValueError(
                f"exponents must be positive, got locate={locate_exponent}, "
                f"refine={refine_exponent}"
            )
        if window_sigma <= 0.0:
            raise ValueError(f"window_sigma must be positive, got {window_sigma}")

        self.locate_exponent = float(locate_exponent)
        self.refine_exponent = float(refine_exponent)
        self.window_sigma = float(window_sigma)
        self.normalised_coords = bool(normalised_coords)

    def forward(self, heatmaps: Tensor) -> tuple[Tensor, Tensor]:
        """Map (B, K, H, W) heatmaps to (B, K, 2) coordinates and (B, K) confidence."""
        if heatmaps.ndim != 4:
            raise ValueError(f"heatmaps must be (B, K, H, W), got shape {tuple(heatmaps.shape)}")

        # fp32 even under autocast: the power needs more mantissa than bf16 has.
        maps = heatmaps.float()
        height, width = maps.shape[-2:]
        xs = torch.arange(width, dtype=maps.dtype, device=maps.device)
        ys = torch.arange(height, dtype=maps.dtype, device=maps.device)

        rectified = torch.relu(maps)

        locate = self._centroid(rectified.pow(self.locate_exponent), xs, ys).detach()

        two_sigma_squared = 2.0 * self.window_sigma * self.window_sigma
        offset_x = xs.view(1, 1, 1, width) - locate[..., 0].unsqueeze(-1).unsqueeze(-1)
        offset_y = ys.view(1, 1, height, 1) - locate[..., 1].unsqueeze(-1).unsqueeze(-1)
        window = torch.exp(-(offset_x * offset_x + offset_y * offset_y) / two_sigma_squared)

        coords = self._centroid(rectified.pow(self.refine_exponent) * window, xs, ys)

        if self.normalised_coords:
            scale = torch.tensor(
                [2.0 / max(width - 1, 1), 2.0 / max(height - 1, 1)],
                dtype=coords.dtype,
                device=coords.device,
            )
            coords = coords * scale - 1.0

        confidence = maps.amax(dim=(-2, -1))
        return coords, confidence

    @staticmethod
    def _centroid(weights: Tensor, xs: Tensor, ys: Tensor) -> Tensor:
        """Centroid of a non-negative weight map; an all-zero map gives the origin, not NaN."""
        total = weights.sum(dim=(-2, -1), keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
        probability = weights / total
        x = (probability.sum(dim=-2) * xs).sum(dim=-1)
        y = (probability.sum(dim=-1) * ys).sum(dim=-1)
        return torch.stack((x, y), dim=-1)
