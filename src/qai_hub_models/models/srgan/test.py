# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------


import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from qai_hub_models.models.srgan.demo import main as demo_main
from qai_hub_models.models.srgan.model import MODEL_ASSET_VERSION, MODEL_ID, SRGAN
from qai_hub_models.models.templates.super_resolution.app import SuperResolutionApp
from qai_hub_models.models.templates.super_resolution.model import IMAGE_ADDRESS
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset, load_image

OUTPUT_IMAGE_ADDRESS = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "srgan_demo_output.png"
)


def test_task() -> None:
    image = load_image(IMAGE_ADDRESS)
    output_image = load_image(OUTPUT_IMAGE_ADDRESS)
    model = SRGAN.from_pretrained()
    app = SuperResolutionApp(model=model)
    app_output_image = app.upscale_image(image)[0]

    np.testing.assert_allclose(
        np.asarray(app_output_image, dtype=np.float32) / 255,
        np.asarray(output_image, dtype=np.float32) / 255,
        rtol=0.02,
        atol=0.2,
    )


def test_demo() -> None:
    demo_main(is_test=True)


@pytest.mark.parametrize("scale_factor", [2, 4, 8])
def test_pretrained_scales(scale_factor: int) -> None:
    """Load the released generator for each scale and check the RGB output."""
    model = SRGAN.from_pretrained(scale_factor).eval()
    with torch.no_grad():
        output = model(torch.full((1, 3, 8, 12), 0.5))
    assert output.shape == (1, 3, 8 * scale_factor, 12 * scale_factor)
    assert 0 <= output.min() <= output.max() <= 1


def test_output_range() -> None:
    """Keep the exported RGB output clipped even for unclipped generators."""
    model = SRGAN(torch.nn.Identity(), 4)
    pixels = torch.tensor([[[[-0.25, 0.5, 1.25]]]])
    torch.testing.assert_close(model(pixels), pixels.clamp(0, 1))


def test_invalid_checkpoint(tmp_path: Path) -> None:
    """Reject a corrupt cached checkpoint before deserialization."""
    checkpoint = tmp_path / "srgan-x4.pt"
    checkpoint.write_bytes(b"corrupt")
    with (
        patch.object(CachedWebModelAsset, "fetch", return_value=checkpoint),
        pytest.raises(ValueError, match="Checksum mismatch"),
    ):
        SRGAN.from_pretrained(4)


def test_external_repo_is_self_contained() -> None:
    """Load upstream resources without a patch or training-only imports."""
    from qai_hub_models.models.srgan.external_repos.srgan_pytorch.srgan.utils.files import (
        CHECKSUMS,
    )

    assert {"srgan-x2.pt", "srgan-x4.pt", "srgan-x8.pt"} <= CHECKSUMS.keys()
    loaded = [
        name
        for name in sys.modules
        if name.endswith(("srgan.engine.trainer", "srgan.losses.content_loss"))
    ]
    assert not loaded
