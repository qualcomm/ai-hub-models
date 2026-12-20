# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Standalone AIMET-ONNX quantization producer for BEVFormer-tiny (MMP-True).

Thin driver: builds the scene-ordered nuScenes calibration dataset, then runs the
standard ``from_pretrained -> quantize -> save_calibrated_checkpoint`` flow. The
manual mixed-precision (MMP) recipe, GridSample->int8 + post-calibration clip, the
``model.core`` ONNX export, and the temporal prev_bev calibration rollout all live
in ``BEVFormerQuantizable`` (model.py: make_quant_sim / _apply_calibration), so the
producer and the on-device consumer build an identical quantizer set.

Calibration data comes from the nuScenes v1.0-mini TRAIN split via
``NuscenesBEVFormerDataset`` (auto-downloaded from
qai-hub-models/datasets/nuscenes/v2/v1.0-mini.tgz); pass ``--data`` to point at a
local copy of that ``.tgz`` archive instead. Writes model.onnx + model.encodings
LOCALLY (never S3) under <output>/bevformer.aimet/.

Example:
    python -m qai_hub_models.models.bevformer.quantize --output ./build/bevformer
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from qai_hub_models.models.bevformer.dataset import (
    NuscenesBEVFormerDataset,
)
from qai_hub_models.models.bevformer.model import BEVFormerQuantizable
from qai_hub_models.utils.base_dataset import DatasetSplit


def build_calib_dataset(data_dir: str | None) -> NuscenesBEVFormerDataset:
    """Instantiate the nuScenes calibration dataset (mini_train, scene-ordered).

    Uses the TRAIN split so calibration data is disjoint from the mini_val
    evaluation set; calibrating on the eval split would bias quantizer ranges
    toward that specific distribution and inflate reported accuracy.

    ``data_dir`` is an optional local path to the ``v1.0-mini.tgz`` archive
    (passed through as the dataset's ``source_dataset_file``, which is extracted
    on fetch); when None the archive is auto-fetched from the S3 asset store.
    """
    return NuscenesBEVFormerDataset(
        source_dataset_file=data_dir,
        split=DatasetSplit.TRAIN,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Quantize BEVFormer-tiny with AIMET-ONNX. Applies the manual "
        "mixed-precision (MMP) recipe, calibrates with full temporal feedback, "
        "and writes model.onnx + model.encodings locally.",
    )
    p.add_argument(
        "--data",
        default=None,
        help="Optional local path to the v1.0-mini.tgz archive. "
        "When omitted, v1.0-mini.tgz is auto-fetched from the "
        "S3 asset store (qai-hub-models/datasets/nuscenes/v2).",
    )
    p.add_argument(
        "--num-calib-frames",
        type=int,
        default=None,
        help="Number of scene-ordered nuScenes frames to calibrate over. "
        "Defaults to the full mini_train split (len(dataset)); capped at it.",
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help="Optional custom model checkpoint .pth. Defaults to the published "
        "BEVFormer checkpoint fetched from the asset store.",
    )
    p.add_argument(
        "--output",
        default=str(Path(__file__).parent / "build" / "bevformer"),
        help="Base output dir. Artifacts go to <output>/bevformer.aimet/ as "
        "model.onnx + model.encodings (the layout the consumer expects). "
        "Defaults to build/bevformer/ inside the bevformer model directory.",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.num_calib_frames is not None and args.num_calib_frames < 1:
        parser.error(
            "--num-calib-frames must be >= 1; "
            "zero or negative runs no calibration and still exports encodings."
        )

    print("\n============ BEVFormer quantize | MMP-True ============")

    dataset = build_calib_dataset(args.data)
    n = (
        len(dataset)
        if args.num_calib_frames is None
        else min(args.num_calib_frames, len(dataset))
    )

    # Producer: make_quant_sim exports model.core + applies the MMP recipe +
    # GridSample->int8; quantize() -> _apply_calibration runs the temporal rollout
    # and clips the GridSample grid input; save_calibrated_checkpoint writes
    # model.onnx + model.encodings under <output>/bevformer.aimet/.
    model = BEVFormerQuantizable.from_pretrained(
        checkpoint=args.checkpoint,
        calibrate=True,
        calib_dataset=dataset,
        num_calib_frames=n,
        use_cuda=torch.cuda.is_available(),
    )
    model.quantize(num_samples=n)
    model.save_calibrated_checkpoint(output_checkpoint=os.path.abspath(args.output))

    out_dir = Path(args.output).resolve() / BEVFormerQuantizable.default_subfolder
    print(f"\nDone. Artifacts written to: {out_dir}")
    print(f"  onnx:      {out_dir / 'model.onnx'}")
    print(f"  encodings: {out_dir / 'model.encodings'}")


if __name__ == "__main__":
    main()
