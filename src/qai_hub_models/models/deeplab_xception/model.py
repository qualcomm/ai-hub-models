# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Self

import torch
from torch import nn

from qai_hub_models.models.deeplab_xception.external_repos import EXTERNAL_REPO_PATHS
from qai_hub_models.models.deeplab_xception.external_repos.segmentron.segmentron.config import (
    cfg,
)
from qai_hub_models.models.deeplab_xception.external_repos.segmentron.segmentron.models.model_zoo import (
    get_segmentation_model,
)
from qai_hub_models.models.templates.deeplab.model import DeepLabV3Model
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset, load_torch
from qai_hub_models.utils.input_spec import (
    ColorFormat,
    ImageMetadata,
    InputSpec,
    IoType,
    TensorSpec,
)

MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 1
DEFAULT_WEIGHTS = CachedWebModelAsset(
    "https://github.com/LikeLy-Journey/SegmenTron/releases/download/v0.1.0/deeplabv3_plus_xception_pascal_voc_segmentron.pth",
    MODEL_ID,
    MODEL_ASSET_VERSION,
    "deeplabv3_plus_xception_pascal_voc_segmentron.pth",
)


class DeeplabXception(DeepLabV3Model):
    def __init__(
        self, deeplabv3_model: torch.nn.Module, normalize_input: bool = False
    ) -> None:
        super().__init__(deeplabv3_model, normalize_input=normalize_input)

    @classmethod
    def from_pretrained(
        cls, weights_url: str | CachedWebModelAsset = DEFAULT_WEIGHTS
    ) -> Self:
        weights = load_torch(weights_url)

        if weights_url == DEFAULT_WEIGHTS:
            config_file = str(
                EXTERNAL_REPO_PATHS["segmentron"]
                / "configs"
                / "pascal_voc_deeplabv3_plus.yaml"
            )
        else:
            raise ValueError("Unrecognized weights")

        cfg.update_from_file(config_file)
        model = get_segmentation_model()
        model.load_state_dict(weights)
        instance = cls(model).eval()
        if (
            hasattr(instance.model, "encoder")
            and hasattr(instance.model.encoder, "named_modules")
            and hasattr(cfg.MODEL, "BN_EPS_FOR_ENCODER")
            and cfg.MODEL.BN_EPS_FOR_ENCODER
        ):
            for _name, module in instance.model.encoder.named_modules():
                if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                    module.eps = cfg.MODEL.BN_EPS_FOR_ENCODER

        return instance

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Run DeepLabV3_Plus_Mobilenet on `image`, and produce a tensor of classes for segmentation.

        Parameters
        ----------
        image
            Pixel values pre-processed for model consumption.
            Range: float[0, 1]
            3-channel Color Space: RGB

        Returns
        -------
        segmentation_mask : torch.Tensor
            Bx21xHxW tensor of class logits per pixel.
        """
        mean = torch.tensor([0.5, 0.5, 0.5])
        std = torch.tensor([0.5, 0.5, 0.5])
        mean = mean.reshape(1, 3, 1, 1)
        std = std.reshape(1, 3, 1, 1)
        normalized_image = (image - mean) / std

        model_out = self.model(normalized_image)
        if isinstance(model_out, tuple):
            model_out = model_out[0]
        return model_out.argmax(1).byte()

    def get_input_spec(
        self,
        batch_size: int = 1,
        height: int = 480,
        width: int = 520,
    ) -> InputSpec:
        return {
            "image": TensorSpec(
                shape=(batch_size, 3, height, width),
                dtype="float32",
                io_type=IoType.IMAGE,
                value_range=(0.0, 1.0),
                image_metadata=ImageMetadata(
                    color_format=ColorFormat.RGB,
                ),
                apply_runtime_channel_reordering=True,
            ),
        }
