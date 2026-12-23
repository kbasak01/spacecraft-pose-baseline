"""Exponential moving average of model weights."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

__all__ = ["ModelEma"]


class ModelEma:
    """Moving average of the whole state dict, including the BatchNorm statistics."""

    def __init__(self, model: nn.Module, *, decay: float, warmup_steps: int) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay must be in [0, 1), got {decay}")
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")

        self.decay = float(decay)
        self.warmup_steps = int(warmup_steps)
        self.steps = 0
        self.shadow: dict[str, torch.Tensor] = {
            key: value.detach().clone() for key, value in model.state_dict().items()
        }

    def effective_decay(self) -> float:
        """The decay at the current step, ramped linearly from 0 over `warmup_steps`."""
        if self.warmup_steps == 0:
            return self.decay
        return self.decay * min(1.0, self.steps / self.warmup_steps)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Fold the current model weights into the average."""
        decay = self.effective_decay()
        for key, value in model.state_dict().items():
            if key not in self.shadow:
                raise KeyError(f"{key!r} is in the model but not in the EMA shadow")
            shadow = self.shadow[key]
            if shadow.is_floating_point():
                shadow.mul_(decay).add_(value.detach(), alpha=1.0 - decay)
            else:  # integer buffers such as num_batches_tracked
                shadow.copy_(value.detach())
        self.steps += 1

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """Write the averaged weights into a model, for evaluation or export."""
        model.load_state_dict(self.shadow)

    def state_dict(self) -> dict[str, Any]:
        """Return the averaged weights and the step counter, for checkpointing."""
        return {
            "shadow": self.shadow,
            "steps": self.steps,
            "decay": self.decay,
            "warmup_steps": self.warmup_steps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore from `state_dict` output."""
        for key in ("shadow", "steps"):
            if key not in state:
                raise KeyError(f"EMA state is missing {key!r}")

        loaded = state["shadow"]
        mismatched = set(self.shadow) ^ set(loaded)
        if mismatched:
            raise KeyError(
                f"EMA state covers different tensors than the model it is being loaded into: "
                f"{sorted(mismatched)[:5]}"
            )
        self.shadow = {
            key: loaded[key].detach().clone().to(shadow.device)
            for key, shadow in self.shadow.items()
        }
        self.steps = int(state["steps"])
