# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import torch

from qai_hub_models.models.toto_2_0.dataset import CONTEXT_LENGTH, PATCH_SIZE
from qai_hub_models.models.toto_2_0.model_patches import (
    causal_standardize,
    denormalize_last_patch,
)
from qai_hub_models.protocols import ExecutableModelProtocol


def finalize_quantiles(quantiles: torch.Tensor) -> torch.Tensor:
    """Replaces infinities with the finite extremes of each horizon, then sorts over quantiles."""
    finite = quantiles.isfinite()
    if not finite.any(dim=-1).all():
        raise ValueError("Quantile row has no finite values to clamp infinities to")
    upper = torch.where(finite, quantiles, -torch.inf).amax(dim=-1, keepdim=True)
    lower = torch.where(finite, quantiles, torch.inf).amin(dim=-1, keepdim=True)
    clamped = torch.where(
        quantiles == torch.inf,
        upper,
        torch.where(quantiles == -torch.inf, lower, quantiles),
    )
    return clamped.sort(dim=1).values


class Toto2App:
    """Validates raw univariate contexts and returns data-space quantiles."""

    def __init__(self, model: ExecutableModelProtocol[torch.Tensor]) -> None:
        self.model = model

    def predict(self, target: np.ndarray) -> np.ndarray:
        """Forecasts ``(B, 1, 512)`` contexts; returns ``(B, 9, 1, 32)`` quantiles."""
        if target.ndim != 3 or target.shape[1:] != (1, CONTEXT_LENGTH):
            raise ValueError(
                f"Expected contexts of shape (B, 1, {CONTEXT_LENGTH}), got {target.shape}"
            )
        if not np.isfinite(target).all():
            raise ValueError(
                "Contexts must be finite; the exported graph has no mask input."
            )
        with torch.no_grad():
            standardized, loc, scale = causal_standardize(
                torch.from_numpy(np.asarray(target, np.float32)), PATCH_SIZE
            )
            last_patch = self.model(standardized)
            quantiles = denormalize_last_patch(last_patch, loc, scale)
        return finalize_quantiles(quantiles).numpy()
