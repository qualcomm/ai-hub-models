# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Self, cast

import torch
from ultralytics.models import YOLO as ultralytics_YOLO
from ultralytics.nn.tasks import DetectionModel

from qai_hub_models.configs.tensor_spec import TensorSpec
from qai_hub_models.models.templates.ultralytics.detect_patches import (
    patch_ultralytics_detection_head,
)
from qai_hub_models.models.templates.yolo.model import Yolo, yolo_detect_postprocess
from qai_hub_models.utils.input_spec import OutputSpec

MODEL_ID = __name__.split(".")[-2]
DEFAULT_WEIGHTS = "yolov3-tinyu.pt"
MODEL_ASSET_VERSION = 1


class YoloV3(Yolo):
    """Exportable YoloV3 bounding box detector, end-to-end."""

    def __init__(
        self, model: DetectionModel, include_postprocessing: bool = True
    ) -> None:
        super().__init__(model=model)
        self.include_postprocessing = include_postprocessing
        patch_ultralytics_detection_head(model)

    @classmethod
    def from_pretrained(
        cls,
        weights_name: str = DEFAULT_WEIGHTS,
        include_postprocessing: bool = True,
    ) -> Self:
        model = cast(DetectionModel, ultralytics_YOLO(weights_name).model)
        return cls(
            model,
            include_postprocessing,
        )

    def forward(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor:
        """
        Run YoloV3 on `image`, and produce a predicted set of bounding boxes and associated class probabilities.

        Parameters
        ----------
        image
            Pixel values pre-processed for encoder consumption.
            Range: float[0, 1]
            3-channel Color Space: RGB

        Returns
        -------
        result : tuple[torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor
            If self.include_postprocessing is True, returns:
            boxes
                Bounding box locations. Shape [batch, num preds, 4] where 4 == (left_x, top_y, right_x, bottom_y).
            scores
                Class scores multiplied by confidence. Shape is [batch, num_preds].
            classes
                Shape is [batch, num_preds] where the last dim is the index of the most probable class of the prediction.

            If self.include_postprocessing is False, returns:
            detector_output
                Shape is [batch, num_preds, k] where, k = # of classes + 5. k is structured as follows [box_coordinates (4), conf (1), # of classes] and box_coordinates are [x_center, y_center, w, h].
        """
        boxes, scores = self.model(image)
        if not self.include_postprocessing:
            return torch.cat([boxes, scores], dim=1)
        boxes, scores, classes = yolo_detect_postprocess(boxes, scores)
        return boxes, scores, classes

    def get_output_spec(self, include_postprocessing: bool = True) -> OutputSpec:
        if include_postprocessing:
            return {
                "boxes": TensorSpec(),
                "scores": TensorSpec(),
                "class_idx": TensorSpec(),
            }
        return {"detector_output": TensorSpec()}
