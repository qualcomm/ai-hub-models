# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Self

import torch

from qai_hub_models.datasets.celebahq import CelebAHQDataset
from qai_hub_models.models.aotgan.external_repos.aotgan.src.model.aotgan import (
    InpaintGenerator,
)
from qai_hub_models.models.templates.repaint.inpaint_evaluator import InpaintEvaluator
from qai_hub_models.models.templates.repaint.model import RepaintModel
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset
from qai_hub_models.utils.base_dataset import BaseDataset
from qai_hub_models.utils.base_evaluator import BaseEvaluator

MODEL_ID = __name__.split(".")[-2]
SUPPORTED_PRETRAINED_MODELS = {"celebahq", "places2"}
DEFAULT_WEIGHTS = "celebahq"
MODEL_ASSET_VERSION = 4


class AOTGAN(RepaintModel):
    """Exportable AOTGAN for Image inpainting"""

    @classmethod
    def from_pretrained(cls, ckpt_name: str = DEFAULT_WEIGHTS) -> Self:
        """
        Load AOTGAN from pretrained weights.

        Parameters
        ----------
        ckpt_name
            Name of the pre-trained model to load. Supported values are 'celebahq' and 'places2'.

        Returns
        -------
        AOTGAN : Self
            An instance of the AOTGAN model loaded with the specified pre-trained weights.
        """
        if ckpt_name not in SUPPORTED_PRETRAINED_MODELS:
            raise ValueError(
                "Unsupported pre_trained model requested. Please provide either 'celebahq' or 'places2'."
            )
        downloaded_model_path = CachedWebModelAsset.from_asset_store(
            MODEL_ID,
            MODEL_ASSET_VERSION,
            f"pretrained_models/{ckpt_name}/G0000000.pt",
        ).fetch()

        # AOT-GAN InpaintGenerator uses ArgParser to
        # initialize model and it uses following two parameters
        #  - rates: default value [1, 2, 4, 8]
        #  - block_num: default value 8
        # creating dummy class with default values to set the same
        class InpaintArgs:
            def __init__(self) -> None:
                self.rates = [1, 2, 4, 8]
                self.block_num = 8

        args = InpaintArgs()
        model = InpaintGenerator(args)
        model.load_state_dict(
            torch.load(downloaded_model_path, map_location="cpu", weights_only=False)
        )
        return cls(model)

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Run AOTGAN Inpaint Generator on `image` with given `mask`
        and generates new high-resolution in-painted image.

        Parameters
        ----------
        image
            Image to which the mask should be applied. [N, C, H, W]
            Range: float[0, 1]
            3-channel color Space: RGB
        mask
            Pixel values pre-processed to have have mask values either 0. or 1.
            Range: float[0, 1] and only values of 0. or 1.
            1-channel binary image.

        Returns
        -------
        inpainted_image : torch.Tensor
            In-painted image for given image and mask of shape [N, C, H, W]
            Range: float[0, 1]
            3-channel color space: RGB
        """
        image_normalized_rgb = image * 2 - 1
        image_masked_normalized_rgb = (image_normalized_rgb * (1 - mask).float()) + mask

        pred_rgb = self.model(image_masked_normalized_rgb, mask)

        pred_rgb_clamped = torch.clamp(pred_rgb, -1, 1)
        pred_rgb_normalized = (pred_rgb_clamped + 1) / 2
        return pred_rgb_normalized * mask + image * (1 - mask)

    def get_evaluator(self) -> BaseEvaluator:
        return InpaintEvaluator()

    @classmethod
    def get_eval_dataset_classes(cls) -> list[type[BaseDataset]]:
        return [CelebAHQDataset]
