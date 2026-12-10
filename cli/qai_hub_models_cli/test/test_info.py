# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
import json
import os
from collections.abc import Generator
from unittest.mock import patch

import pytest

from qai_hub_models_cli.cli import main
from qai_hub_models_cli.proto.model_manifest_pb2 import (
    ModelDomain,
    ModelLicense,
    ModelManifest,
    ModelTag,
    ModelUseCase,
)
from qai_hub_models_cli.proto.model_metadata_pb2 import (
    ModelFileMetadata,
    ModelMetadata,
)
from qai_hub_models_cli.proto.model_release_assets_pb2 import ModelReleaseAssets
from qai_hub_models_cli.proto.platform_pb2 import ChipsetInfo, PlatformInfo
from qai_hub_models_cli.proto.release_manifest_pb2 import ReleaseManifestModelEntry
from qai_hub_models_cli.proto.shared.precision_pb2 import Precision
from qai_hub_models_cli.proto.shared.range_pb2 import IntRange, Range
from qai_hub_models_cli.proto.shared.runtime_pb2 import Runtime
from qai_hub_models_cli.proto.shared.tensor_spec_pb2 import (
    BboxFormat,
    BboxMetadata,
    ColorFormat,
    DType,
    ImageMetadata,
    IoType,
    QuantizationParameters,
    TensorSpec,
)
from qai_hub_models_cli.proto.shared.tool_versions_pb2 import ToolVersions
from qai_hub_models_cli.proto_helpers.model_metadata import format_model_io
from qai_hub_models_cli.versions import MIN_MODEL_FILTER_VERSION


def _fake_model_info() -> ModelManifest:
    return ModelManifest(
        id="mobilenet_v2",
        name="MobileNet V2",
        description="Imagenet classifier and general-purpose backbone.",
        domain=ModelDomain.MODEL_DOMAIN_COMPUTER_VISION,
        use_case=ModelUseCase.MODEL_USE_CASE_IMAGE_CLASSIFICATION,
        tags=[ModelTag.MODEL_TAG_REAL_TIME],
        license_type=ModelLicense.MODEL_LICENSE_APACHE_2_0,
        technical_details=[
            ModelManifest.TechnicalDetail(
                key="Number of parameters", int_value=3500000
            ),
            ModelManifest.TechnicalDetail(key="Model size (MB)", float_value=14.2),
            ModelManifest.TechnicalDetail(key="Architecture", string_value="CNN"),
        ],
        runtime_technical_details=[
            ModelManifest.RuntimeTechnicalDetails(
                runtime=Runtime.RUNTIME_TFLITE,
                technical_details=[
                    ModelManifest.TechnicalDetail(
                        key="Model size (MB)", float_value=5.1
                    ),
                ],
            ),
        ],
    )


def _fake_release_assets() -> ModelReleaseAssets:
    return ModelReleaseAssets(
        model_id="mobilenet_v2",
        assets=[
            ModelReleaseAssets.AssetDetails(
                precision=Precision.PRECISION_FLOAT,
                runtime=Runtime.RUNTIME_TFLITE,
                download_url="https://example.com/mobilenet_v2-tflite-float.zip",
                tool_versions=ToolVersions(tflite="2.16", ai_hub_models="0.45.0"),
            ),
            ModelReleaseAssets.AssetDetails(
                precision=Precision.PRECISION_FLOAT,
                runtime=Runtime.RUNTIME_QNN_CONTEXT_BINARY,
                chipset="qualcomm-snapdragon-8-gen-3",
                download_url="https://example.com/mobilenet_v2-qnn-float-sd8g3.zip",
                tool_versions=ToolVersions(qairt="2.31"),
            ),
        ],
    )


def _fake_platform() -> PlatformInfo:
    return PlatformInfo(
        chipsets=[
            ChipsetInfo(
                name="qualcomm-snapdragon-8-gen-3",
                marketing_name="Snapdragon 8 Gen 3",
            ),
        ],
    )


@pytest.fixture(autouse=True)
def _skip_version_check() -> Generator[None]:
    with patch("qai_hub_models_cli.cli._check_version_match"):
        yield


def _fake_manifest_entry() -> ReleaseManifestModelEntry:
    return ReleaseManifestModelEntry(
        id="mobilenet_v2",
        is_quantized=True,
        supported_runtimes=[Runtime.RUNTIME_TFLITE, Runtime.RUNTIME_ONNX],
        supported_chipsets=["qualcomm-snapdragon-8-gen-3"],
    )


@pytest.fixture
def info_mocks() -> Generator[None]:
    with (
        patch(
            "qai_hub_models_cli.cli.get_model_manifest",
            return_value=_fake_model_info(),
        ),
        patch(
            "qai_hub_models_cli.cli.get_model_release_assets",
            return_value=_fake_release_assets(),
        ),
        patch(
            "qai_hub_models_cli.cli.get_platform",
            return_value=_fake_platform(),
        ),
        patch(
            "qai_hub_models_cli.cli.get_release_manifest_entry",
            return_value=_fake_manifest_entry(),
        ),
    ):
        yield


def test_info_full_output(info_mocks: None, capsys: pytest.CaptureFixture[str]) -> None:
    main(["info", "mobilenet_v2", "-v", str(MIN_MODEL_FILTER_VERSION)])
    output = capsys.readouterr().out
    assert "MobileNet V2" in output
    assert "Imagenet classifier" in output
    assert "Computer Vision" in output
    assert "Image Classification" in output
    assert "Real-Time" in output
    assert "Apache-2.0" in output
    assert "3500000" in output
    assert "14.2" in output
    assert "CNN" in output
    # Quantized + Supported Runtimes/Chipsets (from the manifest entry);
    # chipset shows its marketing name.
    assert "Quantized" in output
    assert "Supported Runtimes" in output
    assert "Supported Chipsets" in output
    assert "Snapdragon 8 Gen 3" in output
    # Runtime-specific technical details get their own titled section.
    assert "Technical Details (tflite)" in output
    assert "5.1" in output


def test_info_json(info_mocks: None, capsys: pytest.CaptureFixture[str]) -> None:
    main(["info", "mobilenet_v2", "-v", str(MIN_MODEL_FILTER_VERSION), "--json"])
    output = json.loads(capsys.readouterr().out)
    assert output["id"] == "mobilenet_v2"


def test_info_download_options(
    info_mocks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["info", "mobilenet_v2"])
    output = capsys.readouterr().out
    assert "Download Options" in output
    assert "tflite" in output
    assert "Universal" in output
    assert "qnn_context_binary" in output
    # Chipsets are shown by marketing name, not raw id.
    assert "Snapdragon 8 Gen 3" in output
    assert "qualcomm-snapdragon-8-gen-3" not in output
    assert "qai-hub-models fetch mobilenet_v2" in output
    assert "-c '<chipset>'" in output
    # SDK Versions column lists all set tool versions.
    assert "SDK Versions" in output
    assert "QAIRT 2.31" in output
    assert "TFLite 2.16" in output
    assert "AI Hub Models 0.45.0" in output


def test_info_minimal_model(capsys: pytest.CaptureFixture[str]) -> None:
    minimal_info = ModelManifest(id="my_model", name="My Model")
    empty_assets = ModelReleaseAssets(model_id="my_model", assets=[])
    with (
        patch("qai_hub_models_cli.cli.get_model_manifest", return_value=minimal_info),
        patch(
            "qai_hub_models_cli.cli.get_model_release_assets",
            return_value=empty_assets,
        ),
        patch(
            "qai_hub_models_cli.cli.get_platform",
            return_value=_fake_platform(),
        ),
        patch(
            "qai_hub_models_cli.cli.get_release_manifest_entry",
            return_value=_fake_manifest_entry(),
        ),
    ):
        main(["info", "my_model"])
    output = capsys.readouterr().out
    assert "My Model" in output
    assert "Domain:" not in output
    assert "Technical Details:" not in output


def test_format_model_io_answers_how_to_call_the_model() -> None:
    # The layout, dtype, range, and color order are what customers otherwise
    # reverse-engineer, so each must reach the table.
    image = TensorSpec(
        name="image",
        shape=[1, 640, 640, 3],
        dtype=DType.DTYPE_UINT8,
        value_range=Range(int_r=IntRange(min=0, max=255)),
        io_type=IoType.IO_TYPE_IMAGE,
        image_metadata=ImageMetadata(color_format=ColorFormat.COLOR_FORMAT_RGB),
    )
    scores = TensorSpec(
        name="scores",
        shape=[1, 8400],
        dtype=DType.DTYPE_UINT8,
        quantization_parameters=QuantizationParameters(scale=0.0039, zero_point=7),
        description="conf",
        io_type=IoType.IO_TYPE_TENSOR,
        softmax_applied=True,
        labels_file="coco_labels.txt",
    )
    boxes = TensorSpec(
        name="boxes",
        shape=[1, 8400, 4],
        io_type=IoType.IO_TYPE_BBOX,
        bbox_metadata=BboxMetadata(bbox_format=BboxFormat.BBOX_FORMAT_XYXY),
    )
    tokens = TensorSpec(
        name="tokens",
        shape=[80, 77],
        dtype=DType.DTYPE_INT32,
        has_batch_dim=False,
    )
    specs = [image, scores, boxes, tokens]
    # A new TensorSpec field must be set here, so this test forces it to be
    # rendered (and asserted) rather than silently dropped from the table.
    assert {f.name for s in specs for f, _ in s.ListFields()} == {
        f.name for f in TensorSpec.DESCRIPTOR.fields
    }
    metadata = ModelMetadata(
        model_files=[
            ModelFileMetadata(
                filename="detector.tflite",
                inputs=[image, TensorSpec(name="mask", shape=[1, 640, 640]), tokens],
                outputs=[scores, boxes],
            )
        ],
        tool_versions=ToolVersions(qairt="2.51", tflite="2.17"),
    )
    # Pin a wide terminal so column wrapping doesn't split asserted substrings.
    with patch("shutil.get_terminal_size", return_value=os.terminal_size((200, 24))):
        output = format_model_io(metadata)
    rows = {
        name: next(line for line in output.splitlines() if f"| {name} " in line)
        for name in ("image", "mask", "scores", "boxes", "tokens")
    }
    assert "no batch dim" in rows["tokens"]
    assert "no batch dim" not in rows["image"]
    assert "[1, 640, 640, 3]" in rows["image"]
    assert "uint8" in rows["image"]
    assert "[0, 255]" in rows["image"]
    assert "RGB" in rows["image"]
    assert "| Scale " in output
    assert "| Zero Point " in output
    assert "| 0.0039 " in rows["scores"]
    assert "| 7 " in rows["scores"]
    assert "conf, softmax applied, labels" in rows["scores"]
    assert "tensor" not in rows["scores"]
    assert "bbox, xyxy" in rows["boxes"]
    assert "Built with: QAIRT 2.51, TFLite 2.17" in output
