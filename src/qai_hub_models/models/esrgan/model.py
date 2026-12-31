# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import os
from typing import Self

import torch

from qai_hub_models.models.esrgan.external_repos.esrgan import (
    RRDBNet_arch as arch,
)
from qai_hub_models.models.templates.super_resolution.model import SuperResolutionModel
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset

MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 2
DEFAULT_WEIGHTS = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "RRDB_ESRGAN_x4.pth"
)
SCALING_FACTOR = 4


class ESRGAN(SuperResolutionModel):
    """Exportable ESRGAN super resolution applications, end-to-end."""

    def __init__(
        self,
        esrgan_model: torch.nn.Module,
    ) -> None:
        super().__init__(esrgan_model, scale_factor=SCALING_FACTOR)

    @classmethod
    def from_pretrained(cls, weights_path: str | None = None) -> Self:
        """Load ESRGAN from a weightfile created by the source ESRGAN repository."""
        # Load PyTorch model from disk
        esrgan_model = _load_esrgan_source_model_from_weights(weights_path)

        return cls(esrgan_model)


def _load_esrgan_source_model_from_weights(
    weights_path: str | os.PathLike | None = None,
) -> torch.nn.Module:
    # Load ESRGAN model from the source repository using the given weights.
    # download the weights file
    if weights_path is None:
        weights_path = DEFAULT_WEIGHTS.fetch()
        print(f"Weights file downloaded as {weights_path}")

    esrgan_model = arch.RRDBNet(3, 3, 64, 23, gc=32)
    esrgan_model.load_state_dict(
        torch.load(weights_path, map_location=torch.device("cpu"), weights_only=False),
        strict=True,
    )
    return esrgan_model
