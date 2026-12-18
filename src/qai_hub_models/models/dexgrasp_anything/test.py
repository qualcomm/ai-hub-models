# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
import numpy as np
import torch

from qai_hub_models.models.dexgrasp_anything import Model
from qai_hub_models.models.dexgrasp_anything.app import encode_scene_cond
from qai_hub_models.models.dexgrasp_anything.constants import D_X
from qai_hub_models.models.dexgrasp_anything.dataset import split_pos_feat
from qai_hub_models.models.dexgrasp_anything.demo import main as demo_main
from qai_hub_models.models.dexgrasp_anything.model import (
    MODEL_ASSET_VERSION,
    MODEL_ID,
    SCENE_ENCODER_SAMPLE_POS_FEAT,
    make_generator,
)
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset, load_numpy
from qai_hub_models.utils.test_helpers import assert_most_close

TEST_SEED = 0
TEST_TS = 50


def test_task() -> None:
    model = Model.from_pretrained()

    pos_feat = torch.from_numpy(load_numpy(SCENE_ENCODER_SAMPLE_POS_FEAT))
    pos, feat = split_pos_feat(pos_feat)

    generator = make_generator(TEST_SEED)
    x_t = torch.randn(1, D_X, generator=generator)
    ts = torch.full((1,), TEST_TS, dtype=torch.int32)

    with torch.no_grad():
        cond = encode_scene_cond(model.scene_encoder, pos, feat)
        eps = model.eps_denoiser(x_t, ts, cond)

    golden_eps_path = CachedWebModelAsset.from_asset_store(
        MODEL_ID, MODEL_ASSET_VERSION, "test_files/golden_eps.npy"
    ).fetch()
    expected_eps = np.load(golden_eps_path)
    assert_most_close(eps.numpy(), expected_eps, diff_tol=0.0, atol=1e-4)


def test_demo() -> None:
    demo_main(is_test=True)
