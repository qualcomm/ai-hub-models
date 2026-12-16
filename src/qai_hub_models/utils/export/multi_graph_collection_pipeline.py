# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""
Export pipeline for multi-graph collection models — sharded LLMs whose
components each contain multiple per-graph DLCs that get linked together into
one context binary per component.

Quantization for these models lives in a separate ``quantize.py`` script;
precision flows in from the caller (typically resolved from the checkpoint by
``qai-hub-models export``).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import qai_hub as hub
from qai_hub_models_cli.errors import CLIRuntimeError, CLIUserError

from qai_hub_models import Precision, TargetRuntime
from qai_hub_models.configs.model_metadata import ModelMetadata
from qai_hub_models.utils.ai_hub_access import can_access_qualcomm_ai_hub
from qai_hub_models.utils.args import get_export_model_name, get_model_kwargs
from qai_hub_models.utils.asset_loaders import ASSET_CONFIG
from qai_hub_models.utils.export.compile import run_multi_graph_collection_compile
from qai_hub_models.utils.export.context import (
    resolve_manifest,
    resolve_model_cls,
    resolve_model_display_name,
    resolve_model_id,
)
from qai_hub_models.utils.export.download import (
    download_multi_graph_collection_model_bundle,
)
from qai_hub_models.utils.export.inference import run_multi_graph_collection_inference
from qai_hub_models.utils.export.link import run_multi_graph_collection_link
from qai_hub_models.utils.export.result import (
    ComponentGroup,
    MultiGraphCollectionExportIntermediates,
    MultiGraphCollectionExportResult,
    MultiGraphComponentGroup,
    validate_export_intermediates,
)
from qai_hub_models.utils.export.summary import (
    extract_tool_versions,
    print_profile_summary,
)
from qai_hub_models.utils.export.upload import upload_multi_graph_collection_source
from qai_hub_models.utils.kwarg_helpers import filter_kwargs
from qai_hub_models.utils.printing import print_tool_versions
from qai_hub_models.utils.qai_hub_helpers import (
    _AIHUB_URL,
    get_device_and_chipset_name,
    get_target_models,
)


def export_model(
    source_dir: Path,
    device: hub.Device,
    precision: Precision,
    components: list[str] | None = None,
    target_runtime: TargetRuntime = TargetRuntime.GENIE,
    export_intermediates: MultiGraphCollectionExportIntermediates | None = None,
    skip_linking: bool = False,
    skip_inferencing: bool = False,
    skip_downloading: bool = False,
    skip_summary: bool = False,
    output_dir: str | None = None,
    compile_options: str = "",
    link_options: str = "",
    inference_options: str = "",
    zip_assets: bool = False,
    **additional_model_kwargs: Any,
) -> MultiGraphCollectionExportResult:
    """
    Six-step recipe for sharded LLMs (``has_multi_graph + is_collection_model``):

        1. Instantiate the model and upload one source per (component, graph),
           deduping per component when the source is shared
        2. Compile each (component, graph) pair to ``target_runtime``
        3. Link each component's compiled DLCs into one context binary (AOT only)
        4. Profile each (component, graph) on a real device
        5. Extract SDK / runtime versions
        6. Download every component's bundle together with combined metadata

    Parameters
    ----------
    source_dir
        On-disk path to the recipe folder (contains ``manifest.yaml`` and
        ``model.py``).
    device
        Hub device to export for.
    precision
        Target precision; for these LLMs typically resolved from the
        checkpoint by the caller.
    components
        Optional subset of components to export. Defaults to all.
    target_runtime
        On-device runtime to target.
    export_intermediates
        Already-built per-(component, graph) assets to start from, in place
        of rebuilding them. If ``compiled_models``/``compile_jobs`` is set,
        it must cover every (component, graph) pair -- upload/compile is
        skipped entirely, not per-pair. If ``source_models`` is set, it's
        used as the starting point for compile instead of re-uploading.
        ``link_jobs``/``inference_jobs`` likewise must cover every component
        to skip linking/inference. A job field takes precedence over its
        sibling model field when both are set.
    skip_linking
        If set, stops after compiling -- skips linking (AOT runtimes only)
        and everything after it.
    skip_inferencing
        If set, skips running the model on a real device.
    skip_downloading
        If set, skips downloading the compiled bundle.
    skip_summary
        If set, skips waiting for and summarizing results.
    output_dir
        Directory to store generated assets. Defaults to ``<cwd>/export_assets``.
    compile_options
        Extra options for the compile job.
    link_options
        Extra options for the link job. Ignored for runtimes that do not link.
    inference_options
        Extra options for the inference job.
    zip_assets
        If set, zip the assets after downloading.
    **additional_model_kwargs
        Any additional keyword arguments passed to ``Model.from_pretrained``.

    Returns
    -------
    MultiGraphCollectionExportResult
        Per-component compile/link/profile jobs and the downloaded bundle path.
    """
    warnings.filterwarnings("ignore")
    assert target_runtime.uses_hub_link, (
        "multi_graph_collection_pipeline.export_model() only supports runtimes "
        f"that use hub.link(), got {target_runtime}"
    )
    # AI Hub: 'Wrapping QNN Context Binary with multiple graphs is currently
    # not supported.'
    assert target_runtime != TargetRuntime.PRECOMPILED_QNN_ONNX, (
        "AI Hub cannot wrap a multi-graph context binary in ONNX, so "
        f"{target_runtime} is not supported for multi-graph models."
    )

    model_id = resolve_model_id(source_dir)
    if not can_access_qualcomm_ai_hub():
        raise CLIRuntimeError(
            "Could not find AI Hub credentials. Sign up at "
            f"{_AIHUB_URL} for free access. To use pre-released assets "
            "without AI Hub credentials, run "
            f"`qai-hub-models fetch {model_id}` instead."
        )

    manifest = resolve_manifest(source_dir)
    model_cls = resolve_model_cls(source_dir)
    display_name = resolve_model_display_name(source_dir)
    additional_model_kwargs["precision"] = precision
    model_name = get_export_model_name(
        model_cls, model_id, precision, additional_model_kwargs
    )
    output_path = Path(output_dir or Path.cwd() / "export_assets")

    _, chipset = get_device_and_chipset_name(device)
    export_intermediates = (
        export_intermediates or MultiGraphCollectionExportIntermediates()
    )

    # 1. Instantiate the model and upload a (component, graph) pair's source if needed.
    model = model_cls.from_pretrained(
        **get_model_kwargs(model_cls, additional_model_kwargs)
    )
    components = components or model.component_names
    for name in components:
        if name not in model.component_names:
            raise CLIUserError(f"Invalid component {name}.")
    input_specs = model.get_input_spec(
        **filter_kwargs(model.get_input_spec, additional_model_kwargs)
    )

    relevant_input_specs = MultiGraphComponentGroup(
        {(c, g): spec for (c, g), spec in input_specs.items() if c in components}
    )

    compile_jobs: MultiGraphComponentGroup[hub.client.CompileJob] | None = (
        export_intermediates.compile_jobs
    )
    compiled_models: MultiGraphComponentGroup[hub.Model] | None = (
        export_intermediates.compiled_models
    )
    validate_export_intermediates(
        export_intermediates,
        target_runtime.uses_hub_link,
        keys=relevant_input_specs,
    )

    # 2. Compile every (component, graph) pair, unless already-compiled
    # assets were supplied.
    if compile_jobs is None and compiled_models is None:
        source_models = export_intermediates.source_models or MultiGraphComponentGroup(
            upload_multi_graph_collection_source(
                model, relevant_input_specs, components
            )
        )
        compile_jobs = run_multi_graph_collection_compile(
            model,
            model_name,
            device,
            target_runtime,
            precision,
            source_models,
            relevant_input_specs,
            components,
            extra_options=compile_options,
        )
    if skip_linking:
        return MultiGraphCollectionExportResult(compile_jobs=compile_jobs)

    link_jobs: ComponentGroup[hub.client.LinkJob] | None = (
        export_intermediates.link_jobs
    )

    # 3. Link each component's compiled DLCs. Chained off the compile jobs
    # without waiting for them.
    target_models: ComponentGroup[hub.Model]
    if link_jobs is None:
        if compiled_models is None:
            assert compile_jobs is not None
            compiled_models = get_target_models(compile_jobs)
        link_jobs = run_multi_graph_collection_link(
            compiled_models,
            device,
            model_name,
            model,
            target_runtime,
            extra_options=link_options,
        )
    target_models = get_target_models(link_jobs)

    inference_opts = model.get_hub_inference_options(
        target_runtime, device, inference_options
    )

    # 4. Profile each (component, graph). The hub target model is selected
    # per-component (link consolidates all graphs of a component into one
    # model); the per-graph options select the graph inside that model.
    inference_jobs: MultiGraphComponentGroup[hub.client.InferenceJob] | None = (
        export_intermediates.inference_jobs
    )
    if inference_jobs is None and not skip_inferencing:
        inference_jobs = run_multi_graph_collection_inference(
            None, model_name, device, inference_opts, target_models, components
        )
    inference_jobs = inference_jobs or MultiGraphComponentGroup()

    # 5. Tool versions.
    if not skip_summary or not skip_downloading:
        first_inference = (
            next(iter(inference_jobs.values()), None) if inference_jobs else None
        )
        first_compile = (
            next(iter(compile_jobs.values()), None) if compile_jobs else None
        )
        tool_versions, tool_versions_from_inference = extract_tool_versions(
            first_inference,
            first_compile,
        )
    else:
        tool_versions, tool_versions_from_inference = None, False

    # 6. Download every component into one bundle.
    download_path: Path | None = None
    metadata: ModelMetadata | None = None
    if not skip_downloading and tool_versions is not None:
        download_path, metadata = download_multi_graph_collection_model_bundle(
            output_dir=output_path
            / ASSET_CONFIG.get_release_asset_name(
                model_id, target_runtime, precision, chipset
            ),
            model=model,
            model_id=model_id,
            model_display_name=display_name,
            runtime=target_runtime,
            precision=precision,
            tool_versions=tool_versions,
            target_models=target_models,
            zip_assets=zip_assets,
            hub_device=device,
            use_case=manifest.use_case,
        )

    if not skip_summary:
        if inference_jobs:
            for inference_job in inference_jobs.values():
                print_profile_summary(inference_job)
        print_tool_versions(tool_versions, tool_versions_from_inference)
        if download_path is not None:
            print(f"{model_name} was saved to {download_path}\n")
        if target_runtime in (TargetRuntime.GENIE, TargetRuntime.GENIEX_QAIRT):
            print(
                "These models can be deployed on-device using the Genie SDK. "
                "For a full tutorial, please follow the instructions here: "
                "https://github.com/quic/ai-hub-apps/tree/main/tutorials/llm_on_genie."
            )
        if target_runtime == TargetRuntime.GENIE:
            min_qnn_sdk = manifest.runtime_technical_details.get(
                target_runtime, {}
            ).get("Minimum QNN SDK version required")
            if min_qnn_sdk is not None:
                print(
                    f"\nThis bundle requires QAIRT/QNN SDK {min_qnn_sdk} or newer. "
                    "Older versions may load the assets but produce incorrect output."
                )

    return MultiGraphCollectionExportResult(
        compile_jobs=compile_jobs,
        link_jobs=link_jobs or None,
        inference_jobs=inference_jobs or None,
        download_path=download_path,
        tool_versions=tool_versions,
        metadata=metadata,
    )
