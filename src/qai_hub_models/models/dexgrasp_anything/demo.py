# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import numpy as np
import torch

from qai_hub_models.models.dexgrasp_anything import App, Model
from qai_hub_models.models.dexgrasp_anything.app import format_grasp_pose
from qai_hub_models.models.dexgrasp_anything.dataset import split_pos_feat
from qai_hub_models.models.dexgrasp_anything.model import MODEL_ASSET_VERSION, MODEL_ID
from qai_hub_models.utils.args import get_model_cli_parser
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset

# Single RealDex point cloud + object name, precomputed so the demo doesn't
# need the full RealDex dataset at runtime. This is raw, unmodified data (not
# a derived model output), so it's hosted on the public asset store.
DEMO_SAMPLE = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "demo_sample.npz"
)


def main(is_test: bool = False) -> None:
    """
    Runs a demo for DexGrasp-Anything: generates a dexterous grasp pose for a
    RealDex object's point cloud.

    This function:
    - Loads pre-trained DexGrasp-Anything scene-encoder and eps-denoiser models.
    - Loads one object's precomputed point cloud (DEMO_SAMPLE).
    - Runs the 100-step DDPM reverse sampler conditioned on that point cloud.
    - Denormalizes the result to metres/radians and prints it if not in test
      mode. The printed pose is not physics-refined -- this repo does not
      ship DexGrasp-Anything's upstream physics-guided refinement step.
    """
    parser = get_model_cli_parser(Model)
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for the initial noise draw. Vary this to see different "
        "grasps generated for the same object.",
    )
    args = parser.parse_args([] if is_test else None)

    sample = np.load(DEMO_SAMPLE.fetch())
    pos_feat = torch.from_numpy(sample["pos_feat"])
    object_name = str(sample["object_name"])
    pos, feat = split_pos_feat(pos_feat)

    model = Model.from_pretrained()
    app = App.from_pretrained(model)
    grasp_pose = app.predict(pos, feat, seed=args.seed)

    if not is_test:
        print(format_grasp_pose(object_name, grasp_pose))


if __name__ == "__main__":
    main()
