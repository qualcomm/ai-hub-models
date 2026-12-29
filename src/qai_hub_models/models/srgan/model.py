# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from typing_extensions import Self

from qai_hub_models.models.srgan.external_repos.srgan_pytorch.srgan.utils.files import (
    CHECKSUMS,
    RELEASE_URL,
)
from qai_hub_models.models.srgan.external_repos.srgan_pytorch.srgan.utils.checkpoint import (
    load_weights,
)
from qai_hub_models.models.templates.super_resolution.model import (
    DEFAULT_SCALE_FACTOR,
    SuperResolutionModel,
)
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset

MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 1


def validate_srgan_scale_factor(scale_factor: int) -> None:
    """Only these scales have pre-trained checkpoints available."""
    valid_scales = [2, 4, 8]
    assert scale_factor in valid_scales, "`scale_factor` must be in : " + ", ".join(
        [str(s) for s in valid_scales]
    )


class SRGAN(SuperResolutionModel):
    """Exportable SRGAN super resolution model, end-to-end."""

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Preserve the exported RGB output range after the upstream refactor."""
        return super().forward(image).clamp(0, 1)

    @classmethod
    def from_pretrained(cls, scale_factor: int = DEFAULT_SCALE_FACTOR) -> Self:
        validate_srgan_scale_factor(scale_factor)

        filename = f"srgan-x{scale_factor}.pt"
        asset = CachedWebModelAsset(
            f"{RELEASE_URL}/{filename}", MODEL_ID, MODEL_ASSET_VERSION, filename
        )
        checkpoint = Path(asset.fetch())
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKSUMS[filename]:
            raise ValueError(f"Checksum mismatch for {checkpoint}")
        return cls(load_weights(checkpoint), scale_factor)
