# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from unittest import mock

import numpy as np
import torch
import torchvision
from qai_hub.client import Device

from qai_hub_models import Precision, TargetRuntime
from qai_hub_models.models.cosplace.external_repos.cosplace.cosplace_model import (
    cosplace_network,
)
from qai_hub_models.models.templates.corevision.image_processing import (
    app_to_net_image_inputs,
    normalize_image_torchvision,
)
from qai_hub_models.models.templates.place_recognition.dataset import (
    TinyTokyoTimeMachineDataset,
)
from qai_hub_models.models.templates.place_recognition.image_utils import (
    resize_to_input_spec,
)
from qai_hub_models.models.templates.place_recognition.model import (
    PlaceRecognitionModel,
)
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset, load_image
from qai_hub_models.utils.base_dataset import BaseDataset
from qai_hub_models.utils.input_spec import InputSpec

MODEL_ID = __name__.split(".")[-2]
# v2: test_images/expected_out.npy changed when resize_to_input_spec picked up
# antialias=True. CachedWebModelAsset caches by (model_id, version, filename)
# with no content hash, so the bump avoids serving a stale v1 download.
MODEL_ASSET_VERSION = 2
DEFAULT_BACKBONE = "ResNet18"
DEFAULT_FC_OUTPUT_DIM = 512

# Full set of (backbone, fc_output_dim) combinations the upstream authors
# released checkpoints for. See hubconf.py::AVAILABLE_TRAINED_MODELS.
AVAILABLE_TRAINED_MODELS: dict[str, list[int]] = {
    "ResNet18": [32, 64, 128, 256, 512],
    "ResNet50": [32, 64, 128, 256, 512, 1024, 2048],
    "ResNet101": [32, 64, 128, 256, 512, 1024, 2048],
    "ResNet152": [32, 64, 128, 256, 512, 1024, 2048],
    "VGG16": [64, 128, 256, 512],
}


_SAMPLE_IMAGE = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "test_images/place_a_1.jpg"
)


def _weights_url(backbone: str, fc_output_dim: int) -> str:
    # Mirrors hubconf.py::get_trained_model's GitHub Releases URL, which is
    # redistributed by the upstream authors (gmberton) themselves and avoids
    # the Google-Drive-only links in the upstream README.
    return (
        "https://github.com/gmberton/CosPlace/releases/download/v1.0/"
        f"{backbone}_{fc_output_dim}_cosplace.pth"
    )


def _torchvision_backbone_without_weights(backbone_name: str) -> torch.nn.Module:
    return getattr(torchvision.models, backbone_name.lower())(weights=None)


class CosPlace(PlaceRecognitionModel):
    """
    CosPlace visual place recognition model.

    Produces an L2-normalized descriptor for an input image that can be
    compared (e.g. via nearest-neighbor search) against a database of
    geo-tagged descriptors to estimate where the image was taken.
    """

    default_height = 512
    default_width = 512

    @classmethod
    def from_pretrained(
        cls,
        backbone: str = DEFAULT_BACKBONE,
        fc_output_dim: int = DEFAULT_FC_OUTPUT_DIM,
        host_device: torch.device | str = torch.device("cpu"),
    ) -> CosPlace:
        if backbone not in AVAILABLE_TRAINED_MODELS:
            raise NotImplementedError(
                f"Unsupported CosPlace backbone {backbone}. "
                f"Must be one of {list(AVAILABLE_TRAINED_MODELS.keys())}"
            )
        if fc_output_dim not in AVAILABLE_TRAINED_MODELS[backbone]:
            raise NotImplementedError(
                f"No pretrained checkpoint for backbone={backbone}, "
                f"fc_output_dim={fc_output_dim}. Available dims for this "
                f"backbone: {AVAILABLE_TRAINED_MODELS[backbone]}"
            )

        # Upstream builds the backbone with ImageNet weights that the CosPlace
        # checkpoint overwrites right after; skip that redundant download.
        with mock.patch.object(
            cosplace_network,
            "get_pretrained_torchvision_model",
            _torchvision_backbone_without_weights,
        ):
            net = cosplace_network.GeoLocalizationNet(backbone, fc_output_dim)
        weights_asset = CachedWebModelAsset(
            _weights_url(backbone, fc_output_dim),
            MODEL_ID,
            MODEL_ASSET_VERSION,
            f"{backbone}_{fc_output_dim}_cosplace.pth",
        )
        # The checkpoint is a plain state_dict fetched from a third-party
        # GitHub release; weights_only=True avoids executing arbitrary code
        # if that asset is ever replaced (CWE-502/494).
        state_dict = torch.load(
            weights_asset.fetch(), map_location="cpu", weights_only=True
        )
        net.load_state_dict(state_dict)
        return cls(model=net).to(host_device)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Run CosPlace and return a place-recognition descriptor.

        Parameters
        ----------
        image
            RGB image tensor of range [0, 1] and shape [N, 3, H, W].

        Returns
        -------
        descriptor : torch.Tensor
            L2-normalized descriptor tensor of shape [N, fc_output_dim].
        """
        image = normalize_image_torchvision(image)
        return self.model(image)

    def _sample_inputs_impl(
        self, input_spec: InputSpec | None = None
    ) -> dict[str, list[np.ndarray]]:
        input_spec = input_spec or self.get_input_spec()
        _, _, height, width = input_spec["image"][0]
        _, nchw = app_to_net_image_inputs(load_image(_SAMPLE_IMAGE))
        resized = resize_to_input_spec(nchw, height, width)
        return {"image": [resized.numpy()]}

    def get_hub_litemp_percentage(self, precision: Precision) -> float:
        """Lite-MP: keep the top 1% most-sensitive ops (GeM's Pow ops) in fp16."""
        return 1.0

    @classmethod
    def get_eval_dataset_classes(cls) -> list[type[BaseDataset]]:
        # The paper's own SF-XL benchmark is gated behind a manual author
        # request, so this public UTM-labeled set (shared with netvlad) is
        # used instead -- it needs no staging.
        return [TinyTokyoTimeMachineDataset]

    def get_calibration_dataset_cls(self) -> type[BaseDataset]:
        return TinyTokyoTimeMachineDataset

    def get_hub_qairt_prepare_options(
        self, target_runtime: TargetRuntime, device: Device
    ) -> str:
        return "--qnn_options default_graph_htp_num_cores=4"
