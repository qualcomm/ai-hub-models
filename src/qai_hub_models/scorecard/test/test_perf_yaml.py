# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
import pytest
from qai_hub_models_cli.proto import model_perf_pb2

from qai_hub_models import Precision, TargetRuntime
from qai_hub_models.core.configs import get_model_perf
from qai_hub_models.scorecard.device import ScorecardDevice, cs_x_elite
from qai_hub_models.utils._perf_helpers import (
    PerfKey,
    drop_chipsets_without_assets,
    drop_entries_for_excluded_devices,
    drop_entries_with_mismatched_aot,
    perf_entries,
    update_entry,
)

# whisper_tiny ships per-chipset context binaries, so the filter applies.
AOT_MODEL = "whisper_tiny"
# act ships universal assets, so the filter must leave its card alone.
JIT_MODEL = "act"


def test_drop_chipsets_without_assets_drops_unbacked() -> None:
    """A claim no published asset backs must not survive."""
    perf = get_model_perf(AOT_MODEL)
    perf.supported_chipsets.append("qualcomm-snapdragon-888")
    drop_chipsets_without_assets(perf, AOT_MODEL)
    assert "qualcomm-snapdragon-888" not in perf.supported_chipsets


def test_drop_chipsets_without_assets_keeps_backed() -> None:
    """A chipset the model ships an asset for is kept even if unprofiled."""
    perf = get_model_perf(AOT_MODEL)
    before = set(perf.supported_chipsets)
    drop_chipsets_without_assets(perf, AOT_MODEL)
    assert "qualcomm-snapdragon-8gen1" in perf.supported_chipsets
    assert set(perf.supported_chipsets) <= before


def test_drop_chipsets_without_assets_does_not_add() -> None:
    """The filter only subtracts; it never introduces a new claim."""
    perf = get_model_perf(AOT_MODEL)
    before = set(perf.supported_chipsets)
    drop_chipsets_without_assets(perf, AOT_MODEL)
    assert not set(perf.supported_chipsets) - before


def test_drop_chipsets_without_assets_rewrites_devices() -> None:
    """supported_devices is derived from the kept chipsets, not left stale."""
    perf = get_model_perf(AOT_MODEL)
    perf.supported_chipsets.append("qualcomm-snapdragon-888")
    drop_chipsets_without_assets(perf, AOT_MODEL)
    assert not any("Galaxy S21" in d for d in perf.supported_devices)


def test_drop_chipsets_without_assets_skips_universal_assets() -> None:
    """A universal asset runs anywhere, so its card must be untouched."""
    perf = get_model_perf(JIT_MODEL)
    before = list(perf.supported_chipsets)
    drop_chipsets_without_assets(perf, JIT_MODEL)
    assert list(perf.supported_chipsets) == before


def test_drop_chipsets_without_assets_ignores_excluded_device_assets() -> None:
    """Collection drops cs_8_gen_3's assets after this step, so they can't back a claim."""
    perf = get_model_perf(AOT_MODEL)
    perf.supported_chipsets.append("qualcomm-snapdragon-8gen3")
    drop_chipsets_without_assets(perf, AOT_MODEL)
    assert "qualcomm-snapdragon-8gen3" not in perf.supported_chipsets
    assert "qualcomm-snapdragon-8gen1" in perf.supported_chipsets


def test_drop_chipsets_without_assets_is_idempotent() -> None:
    perf = get_model_perf(AOT_MODEL)
    drop_chipsets_without_assets(perf, AOT_MODEL)
    once = list(perf.supported_chipsets)
    drop_chipsets_without_assets(perf, AOT_MODEL)
    assert list(perf.supported_chipsets) == once


MIXED_RUNTIMES = [
    TargetRuntime.TFLITE,
    TargetRuntime.QNN_DLC,
    TargetRuntime.QNN_CONTEXT_BINARY,
    TargetRuntime.PRECOMPILED_QNN_ONNX,
    TargetRuntime.VOICE_AI,
]


def _mixed_perf(*devices: ScorecardDevice) -> model_perf_pb2.ModelPerf:
    details = model_perf_pb2.ModelPerf.PerformanceDetails(
        profile_job=model_perf_pb2.ModelPerf.ProfileJob(id="jabcd1234")
    )
    perf = model_perf_pb2.ModelPerf()
    for name in ("A", "B"):
        for device in devices or (cs_x_elite,):
            for runtime in MIXED_RUNTIMES:
                key = PerfKey(Precision.float, name, device, runtime)
                update_entry(perf, key.stamp(details))
    return perf


def _runtimes(
    perf: model_perf_pb2.ModelPerf, component: str = "A"
) -> set[TargetRuntime]:
    return {key.runtime for key in perf_entries(perf) if key.component == component}


@pytest.mark.parametrize(
    ("requires_aot_prepare", "kept"),
    [
        (
            False,
            {
                TargetRuntime.TFLITE,
                TargetRuntime.QNN_DLC,
                TargetRuntime.VOICE_AI,
            },
        ),
        (
            True,
            {
                TargetRuntime.QNN_CONTEXT_BINARY,
                TargetRuntime.PRECOMPILED_QNN_ONNX,
                TargetRuntime.VOICE_AI,
            },
        ),
    ],
)
def test_drop_entries_with_mismatched_aot(
    requires_aot_prepare: bool, kept: set[TargetRuntime]
) -> None:
    """Entries the scorecard can no longer test are dropped; orchestrators are kept."""
    other = ScorecardDevice.get("Samsung Galaxy S25")
    perf = _mixed_perf(cs_x_elite, other)
    drop_entries_with_mismatched_aot(perf, requires_aot_prepare)
    for component in ("A", "B"):
        assert _runtimes(perf, component) == kept
        devices = {
            key.device for key in perf_entries(perf) if key.component == component
        }
        assert devices == {cs_x_elite, other}


def test_drop_entries_for_excluded_devices() -> None:
    """cs_8_gen_3 left the sweep, so its last numbers must not ship in every release."""
    excluded = ScorecardDevice.get("Samsung Galaxy S24")
    perf = _mixed_perf(cs_x_elite, excluded)
    drop_entries_for_excluded_devices(perf, only_components={"A"})
    assert {k.device for k in perf_entries(perf) if k.component == "A"} == {cs_x_elite}
    assert {k.device for k in perf_entries(perf) if k.component == "B"} == {
        cs_x_elite,
        excluded,
    }


def test_drop_entries_with_mismatched_aot_respects_component_filter() -> None:
    perf = _mixed_perf()
    drop_entries_with_mismatched_aot(perf, False, only_components={"A"})
    assert TargetRuntime.QNN_CONTEXT_BINARY not in _runtimes(perf, "A")
    assert _runtimes(perf, "B") == set(MIXED_RUNTIMES)


def test_drop_entries_with_mismatched_aot_removes_emptied_precision() -> None:
    perf = model_perf_pb2.ModelPerf()
    key = PerfKey(Precision.float, "A", cs_x_elite, TargetRuntime.QNN_CONTEXT_BINARY)
    update_entry(perf, key.stamp(model_perf_pb2.ModelPerf.PerformanceDetails()))
    drop_entries_with_mismatched_aot(perf, False)
    assert not any(key.precision == Precision.float for key in perf_entries(perf))
