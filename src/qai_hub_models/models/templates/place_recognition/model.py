# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from qai_hub_models.models.templates.place_recognition.place_recognition_evaluator import (
    DEFAULT_RECALL_VALUES,
    PlaceRecognitionEvaluator,
)
from qai_hub_models.utils.base_evaluator import BaseEvaluator
from qai_hub_models.utils.base_model import BaseModel
from qai_hub_models.utils.input_spec import InputSpec, OutputSpec, TensorSpec


class PlaceRecognitionModel(BaseModel):
    """
    Base class for visual place-recognition models.

    Subclasses take an [N, 3, H, W] RGB image in [0, 1] and return an
    L2-normalized descriptor of shape [N, descriptor_dim]. They set
    `default_height` and `default_width` to their native input size.
    """

    default_height: int
    default_width: int
    # Recall@K values reported by the evaluator. Must include 1.
    recall_values: tuple[int, ...] = DEFAULT_RECALL_VALUES

    def get_input_spec(
        self,
        batch_size: int = 1,
        height: int | None = None,
        width: int | None = None,
    ) -> InputSpec:
        """
        Get the input spec of the model.

        Parameters
        ----------
        batch_size
            Batch size of the image input.
        height
            Input height in pixels. Defaults to the model's native height.
        width
            Input width in pixels. Defaults to the model's native width.

        Returns
        -------
        input_spec : InputSpec
            Spec for the RGB image input.
        """
        height = self.default_height if height is None else height
        width = self.default_width if width is None else width
        return {
            "image": TensorSpec(
                shape=(batch_size, 3, height, width),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            )
        }

    def get_output_spec(self) -> OutputSpec:
        return {"descriptor": TensorSpec()}

    def get_evaluator(self) -> BaseEvaluator:
        return PlaceRecognitionEvaluator(recall_values=self.recall_values)
