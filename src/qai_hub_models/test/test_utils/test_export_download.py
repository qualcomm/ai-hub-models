# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from pathlib import Path

from qai_hub_models import Precision, TargetRuntime
from qai_hub_models.configs.model_metadata import ModelFileMetadata, ModelMetadata
from qai_hub_models.configs.tool_versions import ToolVersions
from qai_hub_models.utils.export.download import _size_on_disk, _total_size_on_disk


def test_size_on_disk_counts_onnx_weights_but_not_other_bundle_files(
    tmp_path: Path,
) -> None:
    # Most of an ONNX model's size is in the external .data file, so leaving it out would
    # under-report by orders of magnitude. metadata.json / labels are not part of the model.
    model_dir = tmp_path / "model_onnx"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"\0" * 100)
    (model_dir / "model.data").write_bytes(b"\0" * 5000)
    (tmp_path / "metadata.json").write_bytes(b"\0" * 7)
    (tmp_path / "labels.txt").write_bytes(b"\0" * 9)

    size = _size_on_disk(
        tmp_path, "model_onnx/model.onnx", {"model_onnx/model.data": "weights"}
    )

    assert size == 5100


def test_total_size_on_disk_counts_supplementary_files_and_shared_weights_once(
    tmp_path: Path,
) -> None:
    # The total is everything a user downloads to run the model, labels included. Two
    # components sharing one weights file must not double-count it.
    (tmp_path / "encoder.onnx").write_bytes(b"\0" * 100)
    (tmp_path / "decoder.onnx").write_bytes(b"\0" * 200)
    (tmp_path / "shared.bin").write_bytes(b"\0" * 5000)
    (tmp_path / "labels.txt").write_bytes(b"\0" * 9)
    (tmp_path / "metadata.json").write_bytes(b"\0" * 7)
    shared = {"shared.bin": "weights"}
    metadata = ModelMetadata(
        runtime=TargetRuntime.ONNX,
        precision=Precision.float,
        tool_versions=ToolVersions(),
        model_files={
            "encoder.onnx": ModelFileMetadata(
                inputs={}, outputs={}, dependency_files=shared
            ),
            "decoder.onnx": ModelFileMetadata(
                inputs={}, outputs={}, dependency_files=shared
            ),
        },
        supplementary_files={"labels.txt": "labels"},
    )

    assert _total_size_on_disk(tmp_path, metadata) == 5309
