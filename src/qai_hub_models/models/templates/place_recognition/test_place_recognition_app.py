# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import pytest
import torch

from qai_hub_models.models.templates.place_recognition.app import PlaceRecognitionApp
from qai_hub_models.models.templates.place_recognition.model import (
    PlaceRecognitionModel,
)

_HEIGHT, _WIDTH = 16, 24


class _TinyModel(PlaceRecognitionModel):
    default_height = _HEIGHT
    default_width = _WIDTH

    @classmethod
    def from_pretrained(cls) -> _TinyModel:
        return cls()


_INPUT_SPEC = _TinyModel().get_input_spec()


class _RecordingModel:
    def __init__(self, return_numpy: bool = False) -> None:
        self.batch_sizes: list[int] = []
        self.return_numpy = return_numpy

    def __call__(self, image: torch.Tensor) -> torch.Tensor | np.ndarray:
        self.batch_sizes.append(image.shape[0])
        assert image.shape[1:] == (3, _HEIGHT, _WIDTH)
        descriptor = image.mean(dim=(2, 3))
        return descriptor.numpy() if self.return_numpy else descriptor


def test_default_input_spec_uses_native_size_and_channel_reordering() -> None:
    spec = _INPUT_SPEC["image"]
    assert spec.shape == (1, 3, _HEIGHT, _WIDTH)
    assert spec.apply_runtime_channel_reordering


def test_input_spec_overrides_size_and_batch() -> None:
    spec = _TinyModel().get_input_spec(batch_size=2, height=8)["image"]
    assert spec.shape == (2, 3, 8, _WIDTH)


def test_batched_tensor_runs_at_batch_size_one() -> None:
    model = _RecordingModel()
    app = PlaceRecognitionApp(model, _INPUT_SPEC)
    batch = torch.rand(3, 3, 40, 40)
    descriptors = app.predict_features(batch)
    assert descriptors.shape == (3, 3)
    assert model.batch_sizes == [1, 1, 1]


def test_multiple_images_and_numpy_outputs() -> None:
    model = _RecordingModel(return_numpy=True)
    app = PlaceRecognitionApp(model, _INPUT_SPEC)
    descriptors = app(torch.rand(1, 3, 32, 32), torch.rand(1, 3, 20, 50))
    assert descriptors.shape == (2, 3)
    assert model.batch_sizes == [1, 1]


def test_no_images_raises() -> None:
    app = PlaceRecognitionApp(_RecordingModel(), _INPUT_SPEC)
    with pytest.raises(ValueError, match="at least one image"):
        app.predict_features()
