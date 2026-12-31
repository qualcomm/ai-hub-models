# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Self, cast

import torch

from qai_hub_models import SampleInputsType
from qai_hub_models.datasets.cocowholebody import CocoWholeBodyDataset
from qai_hub_models.extern.mmengine import patch_mmengine_pkgresources
from qai_hub_models.extern.mmpose import patch_mmpose_no_build_deps
from qai_hub_models.models.rtmpose_body2d.evaluator import WholeBodyPoseEvaluator
from qai_hub_models.models.templates.mmpose.silence import (
    set_mmpose_inferencer_show_progress,
)
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset, load_numpy
from qai_hub_models.utils.base_dataset import BaseDataset
from qai_hub_models.utils.base_evaluator import BaseEvaluator
from qai_hub_models.utils.base_model import BaseModel
from qai_hub_models.utils.input_spec import (
    ColorFormat,
    ImageMetadata,
    InputSpec,
    IoType,
    OutputSpec,
    TensorSpec,
)

with patch_mmpose_no_build_deps(), patch_mmengine_pkgresources():
    from mmpose.apis import MMPoseInferencer
    from mmpose.apis.inferencers.pose2d_inferencer import Pose2DInferencer
    from mmpose.models.data_preprocessors.data_preprocessor import PoseDataPreprocessor
    from mmpose.models.pose_estimators.topdown import TopdownPoseEstimator


MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 1
DEFAULT_INFERENCER_ARCH = "rtmpose-m_8xb64-270e_coco-wholebody-256x192"
# More inferencer architectures for RTMPose can be found here
# https://github.com/open-mmlab/mmpose/tree/configs/RTMPose/body_2d_keypoint/topdown_heatmap/coco

SAMPLE_INPUTS = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "sample_rtmpose_inputs.npy"
)


class RTMPosebody2d(BaseModel):
    """Exportable RTMPose body2d detector, end-to-end."""

    def __init__(self, inferencer: Pose2DInferencer) -> None:
        assert isinstance(inferencer.model, TopdownPoseEstimator)
        super().__init__(inferencer.model)
        self.model: TopdownPoseEstimator

        pre_processor = self.model.data_preprocessor
        assert isinstance(pre_processor, PoseDataPreprocessor)
        self.pre_processor: PoseDataPreprocessor = cast(
            PoseDataPreprocessor, pre_processor
        )

        self.inferencer = inferencer

    @classmethod
    def from_pretrained(cls) -> Self:
        """RTMPose comes from the MMPose library, so we load using an internal config
        rather than a public weights file
        """
        inferencer = MMPoseInferencer(DEFAULT_INFERENCER_ARCH, device="cpu")
        set_mmpose_inferencer_show_progress(inferencer, False)
        assert isinstance(inferencer.inferencer, Pose2DInferencer)
        return cls(cast(Pose2DInferencer, inferencer.inferencer))

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for processing the inout image ad obtaining the model outputs.

        Parameters
        ----------
        image
            Pixel values pre-processed for encoder consumption.
            Range: float[0, 1]
            3-channel Color Space: RGB

        Returns
        -------
        simcc_x : torch.Tensor
            SimCC x-axis predictions with shape (N, 17, 384), where N = batch size,
            17 = number of keypoints, and 384 = SimCC X-axis resolution.
        simcc_y : torch.Tensor
            SimCC Y-axis predictions with shape (N, 17, 512), where N = batch size,
            17 = number of keypoints, and 512 = SimCC Y-axis resolution.
        """
        x = image[:, [2, 1, 0], ...]  # RGB -> BGR
        x = (x - self.pre_processor.mean) / self.pre_processor.std
        return cast(tuple[torch.Tensor, torch.Tensor], self.model._forward(x))

    def _sample_inputs_impl(
        self, input_spec: InputSpec | None = None
    ) -> SampleInputsType:
        return {"image": [load_numpy(SAMPLE_INPUTS)]}

    def get_input_spec(
        self,
        batch_size: int = 1,
        height: int = 256,
        width: int = 192,
    ) -> InputSpec:
        # Get the input specification ordered (name -> (shape, type)) pairs for this model.
        #
        # This can be used with the qai_hub python API to declare
        # the model input specification upon submitting a profile job.
        return {
            "image": TensorSpec(
                shape=(batch_size, 3, height, width),
                dtype="float32",
                io_type=IoType.IMAGE,
                value_range=(0.0, 1.0),
                image_metadata=ImageMetadata(
                    color_format=ColorFormat.RGB,
                ),
            ),
        }

    def get_output_spec(self) -> OutputSpec:
        return {
            "pred_x": TensorSpec(),
            "pred_y": TensorSpec(),
        }

    def get_evaluator(self) -> BaseEvaluator:
        h, w = self.get_input_spec()["image"][0][2:]
        return WholeBodyPoseEvaluator(h, w)

    @classmethod
    def get_eval_dataset_classes(cls) -> list[type[BaseDataset]]:
        return [CocoWholeBodyDataset]

    def get_calibration_dataset_cls(self) -> type[BaseDataset]:
        return CocoWholeBodyDataset
