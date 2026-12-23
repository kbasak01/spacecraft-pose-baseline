"""Keypoint heatmap network."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from speedpose.models.soft_argmax import SoftArgmax2d

__all__ = ["KeypointNet"]

# Each decoder stage doubles the resolution: stride 32 features become stride 4 heatmaps.
_DECODER_STAGES = 3


class KeypointNet(nn.Module):
    """timm encoder, transposed-convolution decoder and soft-argmax head."""

    def __init__(
        self,
        *,
        backbone: str,
        pretrained: bool,
        num_keypoints: int,
        decoder_channels: int,
        heatmap_size: int,
        crop_size: int,
        softargmax_locate_exponent: float,
        softargmax_refine_exponent: float,
        softargmax_window_sigma: float,
    ) -> None:
        super().__init__()
        import timm

        self.encoder = timm.create_model(
            backbone, pretrained=pretrained, features_only=True, in_chans=1
        )
        encoder_channels = int(self.encoder.feature_info.channels()[-1])
        encoder_stride = int(self.encoder.feature_info.reduction()[-1])

        produced = crop_size // encoder_stride * (2**_DECODER_STAGES)
        if produced != heatmap_size:
            raise ValueError(
                f"{backbone} at crop_size {crop_size} reduces by {encoder_stride} and the "
                f"{_DECODER_STAGES}-stage decoder upsamples by {2**_DECODER_STAGES}, giving a "
                f"{produced}x{produced} heatmap, but model.heatmap_size is {heatmap_size}"
            )

        layers: list[nn.Module] = []
        in_channels = encoder_channels
        for _ in range(_DECODER_STAGES):
            layers += [
                nn.ConvTranspose2d(in_channels, decoder_channels, 4, stride=2, padding=1),
                nn.BatchNorm2d(decoder_channels),
                nn.ReLU(inplace=True),
            ]
            in_channels = decoder_channels
        layers.append(nn.Conv2d(decoder_channels, num_keypoints, 1))
        self.decoder = nn.Sequential(*layers)

        self.head = SoftArgmax2d(
            locate_exponent=softargmax_locate_exponent,
            refine_exponent=softargmax_refine_exponent,
            window_sigma=softargmax_window_sigma,
            normalised_coords=False,
        )

        self.num_keypoints = num_keypoints
        self.heatmap_size = heatmap_size
        self.crop_size = crop_size
        # Crop pixels per heatmap pixel.
        self.stride = crop_size / heatmap_size

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return keypoints in crop pixels (B, K, 2), confidence (B, K) and heatmaps (B, K, H, H)."""
        heatmaps = self.decoder(self.encoder(images)[-1])
        coords, confidence = self.head(heatmaps)
        # Inverse of `speedpose.data.heatmaps.crop_to_heatmap`.
        coords = (coords + 0.5) * self.stride - 0.5
        return coords, confidence, heatmaps

    @torch.no_grad()
    def init_heatmap_bias(self, value: float) -> None:
        """Set the bias of the final convolution, so that untrained heatmaps start mostly below 0."""
        final = self.decoder[-1]
        if not isinstance(final, nn.Conv2d) or final.bias is None:
            raise TypeError("expected the decoder to end in a Conv2d with a bias")
        final.bias.fill_(value)
