# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import torch

from qai_hub_models.datasets.pandaset.pandaset_bev import (
    NUM_CAMERAS,
    PandaSetMultiCameraDatasetBase,
)
from qai_hub_models.utils.input_spec import TensorSpec

CVT_GKT_IMAGE_SPEC = TensorSpec(shape=(1, NUM_CAMERAS, 3, 224, 480))

# PandaSet LiDAR frame (x-right, y-forward) -> nuScenes ego frame (x-forward, y-left). The 1 m shift back
# puts the cameras where nuScenes has them (0.03-1.72 m ahead of the ego origin, calibrated_sensor.json).
PANDASET_TO_NUSCENES_EGO = torch.tensor(
    [
        [0.0, 1.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


class PandaSetBevCVTGKTDatasetBase(PandaSetMultiCameraDatasetBase):
    """PandaSet six-camera inputs in the CVT / GKT layout, for calibration."""

    default_image_spec = CVT_GKT_IMAGE_SPEC

    def _get_cvt_gkt_inputs(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Load the six camera views of one frame in the nuScenes ego frame.

        Parameters
        ----------
        index
            Index of the frame.

        Returns
        -------
        images : torch.Tensor
            Shape [6, 3, H, W], float32, RGB in range [0, 1].
        intrinsics : torch.Tensor
            Shape [6, 3, 3], float32. Camera intrinsics adjusted for resize and crop.
        extrinsics : torch.Tensor
            Shape [6, 4, 4], float32. Transforms points from the yaw-only
            ego frame (x-forward, y-left, z-up) into each camera frame.
        """
        frame = self._frames[index]
        images, intrinsics, camera_to_reference = self._get_camera_inputs(
            frame, self._metadata[frame[0]], self.input_height, self.input_width
        )
        extrinsics = torch.inverse(PANDASET_TO_NUSCENES_EGO @ camera_to_reference)
        return images, intrinsics, extrinsics


class PandaSetBevCVTDataset(PandaSetBevCVTGKTDatasetBase):
    """PandaSet calibration inputs for CVT."""

    def __getitem__(
        self, index: int
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], int]:
        """
        Get the CVT inputs of one frame.

        Parameters
        ----------
        index
            Index of the frame.

        Returns
        -------
        input_data : tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            images
                Shape [6, 3, H, W], float32, RGB in range [0, 1].
            inv_intrinsics
                Shape [6, 3, 3], float32. Inverse of the adjusted camera intrinsics.
            inv_extrinsics
                Shape [6, 4, 4], float32. Camera to ego frame.
        label : int
            Dummy label (always 0 - calibration does not need ground truth).
        """
        images, intrinsics, extrinsics = self._get_cvt_gkt_inputs(index)
        return (images, torch.inverse(intrinsics), torch.inverse(extrinsics)), 0

    @classmethod
    def dataset_name(cls) -> str:
        return "pandaset_bev_cvt"


class PandaSetBevGKTDataset(PandaSetBevCVTGKTDatasetBase):
    """PandaSet calibration inputs for GKT."""

    def __getitem__(
        self, index: int
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        int,
    ]:
        """
        Get the GKT inputs of one frame.

        Parameters
        ----------
        index
            Index of the frame.

        Returns
        -------
        input_data : tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            images
                Shape [6, 3, H, W], float32, RGB in range [0, 1].
            intrinsics
                Shape [6, 3, 3], float32. Camera intrinsics adjusted for resize and crop.
            extrinsics
                Shape [6, 4, 4], float32. Ego frame to camera.
            inv_intrinsics
                Shape [6, 3, 3], float32. Inverse of ``intrinsics``.
            inv_extrinsics
                Shape [6, 4, 4], float32. Camera to ego frame.
        label : int
            Dummy label (always 0 - calibration does not need ground truth).
        """
        images, intrinsics, extrinsics = self._get_cvt_gkt_inputs(index)
        return (
            images,
            intrinsics,
            extrinsics,
            torch.inverse(intrinsics),
            torch.inverse(extrinsics),
        ), 0

    @classmethod
    def dataset_name(cls) -> str:
        return "pandaset_bev_gkt"
