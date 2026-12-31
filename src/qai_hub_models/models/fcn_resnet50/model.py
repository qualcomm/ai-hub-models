# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from collections.abc import Sequence
from typing import Self

import torchvision.models as tv_models

from qai_hub_models.models.templates.deeplab.dataset import CocoVocSegDataset
from qai_hub_models.models.templates.deeplab.model import DeepLabV3Model
from qai_hub_models.utils.base_dataset import BaseDataset

MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 1
DEFAULT_WEIGHTS = "COCO_WITH_VOC_LABELS_V1"
NUM_CLASSES = 21


class FCN_ResNet50(DeepLabV3Model):
    """Exportable FCNresNet50 image segmentation applications, end-to-end."""

    @classmethod
    def from_pretrained(cls, weights: str = DEFAULT_WEIGHTS) -> Self:
        model = tv_models.segmentation.fcn_resnet50(weights=weights)
        model.aux_classifier = None
        return cls(model)

    @classmethod
    def get_eval_dataset_classes(cls) -> Sequence[type[BaseDataset]]:
        return [CocoVocSegDataset]
