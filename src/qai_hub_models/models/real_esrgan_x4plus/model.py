# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Self

import torch

from qai_hub_models.extern.basicsr.archs.rrdbnet_arch import RRDBNet
from qai_hub_models.models.templates.super_resolution.model import (
    SuperResolutionModel,
)
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset, load_torch

SCALING_FACTOR = 4

MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 4
DEFAULT_WEIGHTS = "RealESRGAN_x4plus"
DEFAULT_WEIGHTS_URL = CachedWebModelAsset(
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    MODEL_ID,
    MODEL_ASSET_VERSION,
    "RealESRGAN_x4plus.pth",
)
x2PLUS_WEIGHTS = "RealESRGAN_x2plus"
x2PLUS_WEIGHTS_URL = CachedWebModelAsset(
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    MODEL_ID,
    MODEL_ASSET_VERSION,
    "RealESRGAN_x2plus.pth",
)
PRE_PAD = 10


class Real_ESRGAN_x4plus(SuperResolutionModel):
    """Exportable RealESRGAN upscaler, end-to-end."""

    @classmethod
    def from_pretrained(cls, scale_factor: int = SCALING_FACTOR) -> Self:
        """Load RealESRGAN from a weightfile created by the source RealESRGAN repository."""
        # Load PyTorch model from disk
        if scale_factor == 4:
            weights_name = DEFAULT_WEIGHTS  # RealESRGAN_x4plus
        elif scale_factor == 2:
            weights_name = x2PLUS_WEIGHTS  # RealESRGAN_x2plus
        else:
            raise ValueError(f"Unsupported scale_factor: {scale_factor}")
        realesrgan_model = _load_realesrgan_source_model_from_weights(weights_name)

        return cls(realesrgan_model, scale_factor)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return super().forward(image).clamp_(0, 1)


def _get_weightsfile_from_name(
    weights_name: str = DEFAULT_WEIGHTS,
) -> CachedWebModelAsset | str:
    """Convert from names of weights files to the url for the weights file"""
    if weights_name == DEFAULT_WEIGHTS:
        return DEFAULT_WEIGHTS_URL
    if weights_name == x2PLUS_WEIGHTS:
        return x2PLUS_WEIGHTS_URL
    return ""


def _load_realesrgan_source_model_from_weights(weights_name: str) -> torch.nn.Module:
    # Load RealESRGAN model from the source repository using the given weights.
    weights_url = _get_weightsfile_from_name(weights_name)

    if weights_name == DEFAULT_WEIGHTS:  # "RealESRGAN_x4plus"
        scale_factor = 4
    elif weights_name == x2PLUS_WEIGHTS:  # "RealESRGAN_x2plus"
        scale_factor = 2
    else:
        raise ValueError(f"Unknown weights name for model creation: {weights_name}")

    realesrgan_model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=scale_factor,
    )
    pretrained_dict = load_torch(weights_url)

    keyname = "params_ema" if "params_ema" in pretrained_dict else "params"
    realesrgan_model.load_state_dict(pretrained_dict[keyname], strict=True)

    return realesrgan_model
