# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import json
from typing import Self

import torch

from qai_hub_models import Precision
from qai_hub_models.models.mobilenet_v2.external_repos.pytorch_mobilenet_v2.MobileNetV2 import (
    MobileNetV2 as _MobileNetV2,
)
from qai_hub_models.models.templates.imagenet_classifier.model import ImagenetClassifier
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset

MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 1
MOBILENETV2_WEIGHTS = "mobilenet_v2.pth.tar"
# MOBILENETV2_WEIGHTS = "torch_mobilenetv2_w8a8_state_dict.pth"
# from https://github.com/quic/aimet-model-zoo/blob/d09d2b0404d10f71a7640a87e9d5e5257b028802/aimet_zoo_torch/mobilenetv2/model/model_cards/mobilenetv2_w8a8.json
MOBILENETV2_CFG = "mobilenetv2_w8a8.json"


class MobileNetV2(ImagenetClassifier):
    @classmethod
    def from_pretrained(cls, weights: str = MOBILENETV2_WEIGHTS) -> Self:
        model = _load_mobilenet_v2_source_model()
        checkpoint_path = CachedWebModelAsset.from_asset_store(
            MODEL_ID, MODEL_ASSET_VERSION, weights
        ).fetch()
        checkpoint = torch.load(
            checkpoint_path, map_location=torch.device("cpu"), weights_only=False
        )
        # rename classifier.1.weight -> classifier.weight, and bias similarly
        state_dict = {
            k.replace("classifier.1", "classifier"): v for k, v in checkpoint.items()
        }
        model.load_state_dict(state_dict)

        return cls(model)

    def get_hub_litemp_percentage(self, precision: Precision) -> float:
        """Returns the Lite-MP percentage value for the specified mixed precision quantization."""
        return 10


def _load_mobilenet_v2_source_model() -> torch.nn.Module:
    cfg_path = CachedWebModelAsset.from_asset_store(
        MODEL_ID, MODEL_ASSET_VERSION, MOBILENETV2_CFG
    ).fetch()
    with open(cfg_path) as f:
        cfg = json.load(f)
    return _MobileNetV2(
        n_class=cfg["model_args"]["num_classes"],
        input_size=cfg["model_args"]["input_size"],
        width_mult=cfg["model_args"]["width_mult"],
    )
