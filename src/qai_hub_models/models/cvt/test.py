# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

import numpy as np

from qai_hub_models.models.cvt.app import CVTApp
from qai_hub_models.models.cvt.demo import CAM_METADATA, CAMERAS
from qai_hub_models.models.cvt.demo import main as demo_main
from qai_hub_models.models.cvt.model import CVT, MODEL_ASSET_VERSION, MODEL_ID
from qai_hub_models.models.templates.cvt_gkt.pandaset_bev_dataset import (
    PandaSetBevCVTDataset,
)
from qai_hub_models.utils.asset_loaders import (
    CachedWebModelAsset,
    load_image,
    load_json,
    load_numpy,
)

EXPECTED_OUTPUT = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "expected_bev.npy"
)


def test_task() -> None:
    model = CVT.from_pretrained(ckpt_name="vehicles_50k")
    app = CVTApp(model, ckpt_name="vehicles_50k")

    cam_paths = {k: str(v.fetch()) for k, v in CAMERAS.items()}
    cam_metadata = load_json(CAM_METADATA.fetch())
    images_list = [load_image(cam_paths[cam]) for cam in cam_paths]

    bev = app.predict_from_images(images_list, cam_metadata, raw_output=True)

    expected = load_numpy(EXPECTED_OUTPUT.fetch())
    np.testing.assert_allclose(np.array(bev), expected, rtol=1e-02, atol=1e-02)


def test_demo() -> None:
    demo_main(is_test=True)


def test_calibration_dataset() -> None:
    model = CVT.__new__(CVT)
    assert model.get_calibration_dataset_cls() is PandaSetBevCVTDataset

    spec = model.get_input_spec()
    inputs, _ = PandaSetBevCVTDataset()[0]
    for name, tensor in zip(spec, inputs, strict=True):
        assert tensor.shape == spec[name][0][1:]
    # inv_extrinsics is camera -> ego; the front camera must look along ego +x
    # and sit ahead of the nuScenes-style rear-axle origin.
    assert inputs[2][1, 0, 2] > 0.9
    assert inputs[2][1, 0, 3] > 1.0
