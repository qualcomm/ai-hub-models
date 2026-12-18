# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import torch

from qai_hub_models.models.cosplace.app import CosPlaceApp
from qai_hub_models.models.cosplace.demo import (
    PLACE_A_IMAGE_1,
    PLACE_A_IMAGE_2,
    PLACE_B_IMAGE,
)
from qai_hub_models.models.cosplace.demo import main as demo_main
from qai_hub_models.models.cosplace.model import (
    MODEL_ASSET_VERSION,
    MODEL_ID,
    CosPlace,
)
from qai_hub_models.models.templates.corevision.image_processing import (
    app_to_net_image_inputs,
)
from qai_hub_models.models.templates.place_recognition.image_utils import (
    resize_to_input_spec,
)
from qai_hub_models.utils.asset_loaders import (
    CachedWebModelAsset,
    load_image,
    load_numpy,
)
from qai_hub_models.utils.test_helpers import assert_most_close

IMAGE_A1 = PLACE_A_IMAGE_1
IMAGE_A2 = PLACE_A_IMAGE_2
IMAGE_B = PLACE_B_IMAGE
# Regression lock, not an upstream/paper reference value: computed by running
# CosPlace.from_pretrained() on IMAGE_A1 with this file's own preprocessing.
EXPECTED_OUT = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "test_images/expected_out.npy"
)


def test_task() -> None:
    model = CosPlace.from_pretrained()
    input_spec = model.get_input_spec()
    app = CosPlaceApp(model, input_spec)

    descriptors = app.predict_features(
        load_image(IMAGE_A1), load_image(IMAGE_A2), load_image(IMAGE_B)
    )
    desc_a1, desc_a2, desc_b = descriptors[0], descriptors[1], descriptors[2]

    expected = load_numpy(EXPECTED_OUT)
    # Tolerant of torch/BLAS version drift; both descriptors are L2-normalized.
    assert float(np.dot(desc_a1.ravel(), expected.ravel())) > 0.9999
    assert_most_close(desc_a1, expected, diff_tol=0.0, rtol=0.0, atol=1e-3)

    sim_same = float(np.dot(desc_a1, desc_a2))
    sim_diff_a1_b = float(np.dot(desc_a1, desc_b))
    sim_diff_a2_b = float(np.dot(desc_a2, desc_b))

    assert sim_same > sim_diff_a1_b, (
        f"Expected same-place similarity ({sim_same:.4f}) > "
        f"Place A img1 vs Place B ({sim_diff_a1_b:.4f})"
    )
    assert sim_same > sim_diff_a2_b, (
        f"Expected same-place similarity ({sim_same:.4f}) > "
        f"Place A img2 vs Place B ({sim_diff_a2_b:.4f})"
    )


def test_batched_tensor_matches_individual_images() -> None:
    model = CosPlace.from_pretrained()
    input_spec = model.get_input_spec()
    app = CosPlaceApp(model, input_spec)
    height, width = input_spec["image"][0][2:4]

    images = [load_image(IMAGE_A1), load_image(IMAGE_B)]
    individual = app.predict_features(*images)
    batch = torch.cat(
        [
            resize_to_input_spec(app_to_net_image_inputs(image)[1], height, width)
            for image in images
        ]
    )
    batched = app.predict_features(batch)

    assert batched.shape == individual.shape
    np.testing.assert_allclose(batched, individual, atol=1e-4)


def test_demo() -> None:
    demo_main(is_test=True)
