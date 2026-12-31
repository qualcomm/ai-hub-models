# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Any, Self

import torchvision.models as tv_models

from qai_hub_models.models.templates.video_classifier.model import (
    KineticsClassifier,
    SimpleAvgPool,
)

MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 1
DEFAULT_WEIGHTS = tv_models.video.R2Plus1D_18_Weights.DEFAULT


class ResNet2Plus1D(KineticsClassifier):
    def __init__(self, model: Any) -> None:
        super().__init__(model)

    @classmethod
    def from_pretrained(
        cls,
        weights: Any = DEFAULT_WEIGHTS,
    ) -> Self:
        net = tv_models.video.r2plus1d_18(weights)
        net.avgpool = SimpleAvgPool()
        return cls(net)
