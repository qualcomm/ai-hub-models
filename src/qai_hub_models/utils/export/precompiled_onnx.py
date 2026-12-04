# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Compile linked QNN context binaries into ONNX files (precompiled_qnn_onnx only)."""

from __future__ import annotations

import qai_hub as hub

from qai_hub_models import TargetRuntime
from qai_hub_models.utils.export.result import ComponentGroup


def run_precompiled_onnx_compile(
    context_binary: hub.Model,
    device: hub.Device,
    model_name: str,
    target_runtime: TargetRuntime,
) -> hub.client.CompileJob:
    """Compile a linked context binary into a precompiled ONNX file."""
    assert target_runtime == TargetRuntime.PRECOMPILED_QNN_ONNX, (
        f"run_precompiled_onnx_compile() is only for {TargetRuntime.PRECOMPILED_QNN_ONNX}, "
        f"got {target_runtime}"
    )
    print(f"Compiling {model_name} context binary into ONNX")
    # AI Hub rejects compile options and input specs for ONNX-embeddable models.
    return hub.submit_compile_job(model=context_binary, device=device, name=model_name)


def run_collection_precompiled_onnx_compile(
    context_binaries: ComponentGroup[hub.Model],
    device: hub.Device,
    model_name: str,
    target_runtime: TargetRuntime,
) -> ComponentGroup[hub.client.CompileJob]:
    """Compile each component's linked context binary into a precompiled ONNX file."""
    assert target_runtime == TargetRuntime.PRECOMPILED_QNN_ONNX, (
        f"run_collection_precompiled_onnx_compile() is only for "
        f"{TargetRuntime.PRECOMPILED_QNN_ONNX}, got {target_runtime}"
    )
    compile_jobs: ComponentGroup[hub.client.CompileJob] = ComponentGroup()
    for name, context_binary in context_binaries.items():
        print(f"Compiling {name} context binary into ONNX")
        compile_jobs[name] = hub.submit_compile_job(
            model=context_binary,
            device=device,
            name=f"{model_name}_{name}",
        )
    return compile_jobs
