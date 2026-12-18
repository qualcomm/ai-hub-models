# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import numpy as np

from qai_hub_models.models.cosplace.app import CosPlaceApp
from qai_hub_models.models.cosplace.model import (
    MODEL_ASSET_VERSION,
    MODEL_ID,
    CosPlace,
)
from qai_hub_models.utils.args import get_model_cli_parser, model_from_cli_args
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset, load_image

# Sourced from Wikimedia Commons, licensed CC BY-SA 4.0 (downscaled to a
# 1024px longest side, otherwise unmodified):
# place_a_1.jpg: "Transamerica Pyramid corner from street level 1.JPG" by
#   BrokenSphere.
#   https://commons.wikimedia.org/wiki/File:Transamerica_Pyramid_corner_from_street_level_1.JPG
# place_a_2.jpg: "Transamerica Pyramid corner from street level 2.JPG" by
#   BrokenSphere.
#   https://commons.wikimedia.org/wiki/File:Transamerica_Pyramid_corner_from_street_level_2.JPG
# place_b.jpg: "Golden Gate Bridge as seen from Marshall's Beach, March
#   2018.jpg" by Frank Schulenburg.
#   https://commons.wikimedia.org/wiki/File:Golden_Gate_Bridge_as_seen_from_Marshall%E2%80%99s_Beach,_March_2018.jpg
PLACE_A_IMAGE_1 = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "test_images/place_a_1.jpg"
)
PLACE_A_IMAGE_2 = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "test_images/place_a_2.jpg"
)
PLACE_B_IMAGE = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "test_images/place_b.jpg"
)


def cosplace_demo(model_cls: type[CosPlace], is_test: bool = False) -> None:
    parser = get_model_cli_parser(model_cls)
    parser.add_argument(
        "--image-place-a1",
        type=str,
        default=str(PLACE_A_IMAGE_1),
        help="First image of Place A (path or URL).",
    )
    parser.add_argument(
        "--image-place-a2",
        type=str,
        default=str(PLACE_A_IMAGE_2),
        help="Second image of Place A, different viewpoint (path or URL).",
    )
    parser.add_argument(
        "--image-place-b",
        type=str,
        default=str(PLACE_B_IMAGE),
        help="Image of a different Place B (path or URL).",
    )
    args = parser.parse_args([] if is_test else None)

    model = model_from_cli_args(model_cls, args)
    input_spec = model.get_input_spec()
    app = CosPlaceApp(model, input_spec)
    print("Model loaded.\n")

    img_a1 = load_image(args.image_place_a1)
    img_a2 = load_image(args.image_place_a2)
    img_b = load_image(args.image_place_b)

    descriptors = app.predict_features(img_a1, img_a2, img_b)
    desc_a1, desc_a2, desc_b = descriptors[0], descriptors[1], descriptors[2]

    sim_same = float(np.dot(desc_a1, desc_a2))
    sim_diff_a1_b = float(np.dot(desc_a1, desc_b))
    sim_diff_a2_b = float(np.dot(desc_a2, desc_b))

    if not is_test:
        print("Place Recognition Cosine Similarity Results")
        print("=" * 45)
        print(f"  Place A (img1) vs Place A (img2) : {sim_same:.4f}  [same place]")
        print(
            f"  Place A (img1) vs Place B        : {sim_diff_a1_b:.4f}  [different place]"
        )
        print(
            f"  Place A (img2) vs Place B        : {sim_diff_a2_b:.4f}  [different place]"
        )
        print("=" * 45)
        if sim_same > sim_diff_a1_b and sim_same > sim_diff_a2_b:
            print(
                "[PASS] Same-place pair scores higher than cross-place pairs — place recognition working as expected."
            )
        else:
            print(
                "[WARN] Unexpected ordering — these images may not be distinctive "
                "enough for reliable place recognition."
            )

        print(
            f"Input images: {args.image_place_a1}, {args.image_place_a2}, {args.image_place_b}"
        )


def main(is_test: bool = False) -> None:
    cosplace_demo(CosPlace, is_test=is_test)


if __name__ == "__main__":
    main()
