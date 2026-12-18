# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from PIL.Image import Image

from qai_hub_models.models.templates.corevision.image_processing import (
    app_to_net_image_inputs,
)
from qai_hub_models.models.templates.place_recognition.image_utils import (
    resize_to_input_spec,
)
from qai_hub_models.utils.input_spec import InputSpec


class PlaceRecognitionApp:
    """
    Generates L2-normalized place-recognition descriptors from images.

    Images are resized to the model's input resolution and run one at a time,
    since AI Hub-compiled models are fixed at batch size 1. Descriptors can be
    compared via cosine similarity or nearest-neighbor search against a
    database of geo-tagged descriptors.
    """

    def __init__(
        self,
        model: Callable[[torch.Tensor], torch.Tensor | np.ndarray],
        input_spec: InputSpec | None = None,
    ) -> None:
        self.model = model
        if input_spec is None:
            input_spec = model.get_input_spec()  # type: ignore[attr-defined]
        shape = input_spec["image"][0]
        self.input_height: int = shape[2]
        self.input_width: int = shape[3]

    def predict_features(
        self, *images: torch.Tensor | np.ndarray | Image
    ) -> np.ndarray:
        """
        Generate place-recognition descriptors for one or more input images.

        Parameters
        ----------
        *images
            One or more input images, each as a PIL Image, numpy array
            (H W C x uint8), or PyTorch tensor ([N] C H W x fp32, range [0, 1]).
            Batched tensors are split so the model always runs at batch size 1.

        Returns
        -------
        descriptors : np.ndarray
            Array of shape [N, descriptor_dim] containing one L2-normalized
            descriptor per input image.
        """
        if not images:
            raise ValueError("predict_features needs at least one image.")
        descriptors = []
        for image in images:
            _, nchw = app_to_net_image_inputs(image)
            resized = resize_to_input_spec(nchw, self.input_height, self.input_width)
            for single in resized.split(1, dim=0):
                output = self.model(single.contiguous())
                descriptors.append(torch.as_tensor(output).detach().cpu().numpy())
        return np.concatenate(descriptors, axis=0)

    def __call__(self, *images: torch.Tensor | np.ndarray | Image) -> np.ndarray:
        return self.predict_features(*images)

    predict = predict_features
