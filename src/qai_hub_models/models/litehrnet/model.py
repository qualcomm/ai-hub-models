# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Self, cast

import torch
from qai_hub.client import Device

from qai_hub_models import (
    Precision,
    SampleInputsType,
    TargetRuntime,
)
from qai_hub_models.datasets.cocowholebody import CocoWholeBodyDataset
from qai_hub_models.extern.mmengine import patch_mmengine_pkgresources
from qai_hub_models.extern.mmpose import patch_mmpose_no_build_deps
from qai_hub_models.models.litehrnet.evaluator import LiteHRNetPoseEvaluator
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
    from mmpose.codecs.msra_heatmap import MSRAHeatmap
    from mmpose.models.heads.heatmap_heads.heatmap_head import HeatmapHead
    from mmpose.models.pose_estimators.topdown import TopdownPoseEstimator


MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 1

# More inferencer architectures for litehrnet can be found here
# https://github.com/open-mmlab/mmpose/tree/main/configs/body_2d_keypoint/topdown_heatmap/coco
DEFAULT_INFERENCER_ARCH = "td-hm_litehrnet-18_8xb64-210e_coco-256x192"

SAMPLE_INPUTS = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "sample_hrnet_inputs.npy"
)


class LiteHRNet(BaseModel):
    """Exportable LiteHRNet pose joint detector, end-to-end."""

    def __init__(self, inferencer: MMPoseInferencer) -> None:
        assert isinstance(inferencer.inferencer.model, TopdownPoseEstimator)
        super().__init__(inferencer.inferencer.model)
        self.model: TopdownPoseEstimator

        head = cast(HeatmapHead, self.model.head)
        assert isinstance(head, HeatmapHead)
        head_decoder = cast(MSRAHeatmap, head.decoder)
        assert isinstance(head_decoder, MSRAHeatmap)

        self.inferencer = inferencer
        self.pre_processor = self.model.data_preprocessor
        self.H, self.W = head_decoder.heatmap_size
        self.K = head.out_channels
        self.B = 1

    @classmethod
    def from_pretrained(cls, inferencer_arch: str = DEFAULT_INFERENCER_ARCH) -> Self:
        """LiteHRNet comes from the MMPose library, so we load using an internal config
        rather than a public weights file
        """
        inferencer = MMPoseInferencer(inferencer_arch, device="cpu")
        set_mmpose_inferencer_show_progress(inferencer, False)
        return cls(inferencer)

    def forward(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Run LiteHRNet on `image`, and produce an upscaled image

        Parameters
        ----------
        image
            Pixel values pre-processed for encoder consumption.
            Range: float[0, 1]
            3-channel Color Space: RGB

        Returns
        -------
        keypoints : torch.Tensor
            1x17x2 array of coordinate pairs (in x,y format) denoting joint keypoints in the original image.
        scores : torch.Tensor
            1x17 array of float[0,1] denoting the score of each corresponding keypoint.
        heatmaps : torch.Tensor
            1x17 array of 64x48 heatmaps. These hold the raw confidence values of the locations
            of each joint in the image. The keypoints and scores are derived from this.
        """
        # Preprocess
        x = image[:, [2, 1, 0], ...]  # RGB -> BGR
        x = (x - self.pre_processor.mean) / self.pre_processor.std

        # Model prediction
        heatmaps = self.model._forward(x)
        assert isinstance(heatmaps, torch.Tensor)

        batch_size = heatmaps.shape[0]
        num_keypoints = heatmaps.shape[1]

        # Reshape heatmaps to [B, K, H*W]
        heatmaps_flatten = heatmaps.view(batch_size, num_keypoints, -1)

        # Get max indices and values for each keypoint in each image
        scores, indices = torch.max(heatmaps_flatten, dim=2)

        # Convert flat indices to (x,y) coordinates
        y_locs = (indices // self.H).type(torch.float32)
        x_locs = (indices % self.H).type(torch.float32)

        keypoints = torch.stack((x_locs, y_locs), dim=-1)  # [B, K, 2]

        return keypoints, scores, heatmaps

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

    def _sample_inputs_impl(
        self, input_spec: InputSpec | None = None
    ) -> SampleInputsType:
        return {"image": [load_numpy(SAMPLE_INPUTS)]}

    def get_hub_compile_options(
        self,
        target_runtime: TargetRuntime,
        precision: Precision,
        other_compile_options: str = "",
        device: Device | None = None,
        context_graph_name: str | None = None,
    ) -> str:
        compile_options = super().get_hub_compile_options(
            target_runtime, precision, other_compile_options, device, context_graph_name
        )
        if target_runtime != TargetRuntime.ONNX:
            compile_options += " --truncate_64bit_tensors"

        return compile_options

    def get_output_spec(self) -> OutputSpec:
        return {
            "keypoints": TensorSpec(),
            "scores": TensorSpec(),
            "heatmaps": TensorSpec(),
        }

    def get_evaluator(self) -> BaseEvaluator:
        return LiteHRNetPoseEvaluator()

    @classmethod
    def get_eval_dataset_classes(cls) -> list[type[BaseDataset]]:
        return [CocoWholeBodyDataset]

    def get_calibration_dataset_cls(self) -> type[BaseDataset]:
        return CocoWholeBodyDataset
