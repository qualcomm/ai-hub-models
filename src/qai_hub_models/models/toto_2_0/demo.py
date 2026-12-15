# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from pathlib import Path

import numpy as np

from qai_hub_models import Precision
from qai_hub_models.models.toto_2_0 import MODEL_ID, App, Model
from qai_hub_models.models.toto_2_0.dataset import CONTEXT_LENGTH
from qai_hub_models.utils.args import (
    demo_model_from_cli_args,
    get_model_cli_parser,
    get_on_device_demo_parser,
    validate_on_device_demo_args,
)

DEMO_SEED = 0


def _synthetic_context() -> np.ndarray:
    rng = np.random.default_rng(DEMO_SEED)
    steps = np.arange(CONTEXT_LENGTH, dtype=np.float32)
    seasonal = 10.0 * np.sin(2 * np.pi * steps / 24.0)
    noise = rng.normal(scale=1.0, size=CONTEXT_LENGTH).astype(np.float32)
    return (100.0 + seasonal + noise)[np.newaxis, np.newaxis]


def main(is_test: bool = False) -> None:
    parser = get_model_cli_parser(Model)
    parser = get_on_device_demo_parser(
        parser,
        add_output_dir=True,
        supported_precisions={Precision.float},
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="npz with a 'target' array of raw contexts, shape (B, 1, 512). "
        "Defaults to a synthetic seasonal series.",
    )
    args = parser.parse_args([] if is_test else None)
    validate_on_device_demo_args(args, MODEL_ID)

    if args.bundle is None:
        target = _synthetic_context()
    else:
        with np.load(args.bundle, allow_pickle=False) as bundle:
            target = bundle["target"].astype(np.float32)

    model = demo_model_from_cli_args(Model, MODEL_ID, args)
    quantiles = App(model).predict(target)
    if is_test:
        return

    output_dir = (
        Path(args.output_dir) if args.output_dir else Path(f"./build/{MODEL_ID}/demo")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / "forecast.npz", quantiles=quantiles)
    print(f"model={MODEL_ID} forecast saved to {output_dir / 'forecast.npz'}")
    print(f"{'step':>4} {'p10':>10} {'p50':>10} {'p90':>10}")
    # Symmetric levels, so the middle quantile is the median.
    median_index = quantiles.shape[1] // 2
    for step in range(quantiles.shape[-1]):
        print(
            f"{step + 1:>4} {quantiles[0, 0, 0, step]:>10.4f} "
            f"{quantiles[0, median_index, 0, step]:>10.4f} "
            f"{quantiles[0, -1, 0, step]:>10.4f}"
        )


if __name__ == "__main__":
    main()
