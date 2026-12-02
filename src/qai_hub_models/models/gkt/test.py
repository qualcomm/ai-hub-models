# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

import numpy as np

from qai_hub_models.models.gkt.app import GKTApp
from qai_hub_models.models.gkt.demo import CAM_METADATA, CAMERAS
from qai_hub_models.models.gkt.demo import main as demo_main
from qai_hub_models.models.gkt.model import GKT, MODEL_ASSET_VERSION, MODEL_ID
from qai_hub_models.models.templates.cvt_gkt.pandaset_bev_dataset import (
    PandaSetBevGKTDataset,
)
from qai_hub_models.utils.asset_loaders import (
    CachedWebModelAsset,
    load_image,
    load_json,
    load_numpy,
)

EXPECTED_OUTPUT = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "bev_output.npy"
)


def test_task() -> None:
    model = GKT.from_pretrained()
    h, w = model.get_input_spec()["image"][0][3:]
    app = GKTApp(model, ckpt_name="vehicle", target_height=h, target_width=w)

    cam_paths = {k: str(v.fetch()) for k, v in CAMERAS.items()}
    cam_metadata = load_json(CAM_METADATA.fetch())
    images_list = [load_image(cam_paths[cam]) for cam in cam_paths]

    bev = app.predict_from_images(images_list, cam_metadata, raw_output=True)
    expected = load_numpy(EXPECTED_OUTPUT.fetch())
    np.testing.assert_allclose(np.array(bev), expected, rtol=1e-02, atol=1e-02)


def test_demo() -> None:
    demo_main(is_test=True)


def test_calibration_dataset() -> None:
    model = GKT.__new__(GKT)
    assert model.get_calibration_dataset_cls() is PandaSetBevGKTDataset

    spec = model.get_input_spec()
    inputs, _ = PandaSetBevGKTDataset()[0]
    for name, tensor in zip(spec, inputs, strict=True):
        assert tensor.shape == spec[name][0][1:]
    # inv_extrinsics is camera -> ego; the front camera must look along ego +x
    # and sit ahead of the nuScenes-style rear-axle origin.
    assert inputs[4][1, 0, 2] > 0.9
    assert inputs[4][1, 0, 3] > 1.0
