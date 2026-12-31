# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Self

import torch
import torchvision.models as tv_models
from torchvision.models.swin_transformer import PatchMerging, ShiftedWindowAttention

from qai_hub_models.models.templates.common import replace_module_recursively
from qai_hub_models.models.templates.imagenet_classifier.model import ImagenetClassifier
from qai_hub_models.models.templates.swin.swin_transformer import (
    AutoSplitLinear,
    ShiftedWindowAttentionInf,
)

MODEL_ID = __name__.split(".")[-2]
DEFAULT_WEIGHTS = "IMAGENET1K_V1"


class SwinSmall(ImagenetClassifier):
    @classmethod
    def from_pretrained(cls, weights: str = DEFAULT_WEIGHTS) -> Self:
        net = tv_models.swin_s(weights=weights)
        replace_module_recursively(
            net, ShiftedWindowAttention, ShiftedWindowAttentionInf
        )
        replace_module_recursively(
            net, torch.nn.Linear, AutoSplitLinear, parent_module=PatchMerging
        )
        return cls(net)
