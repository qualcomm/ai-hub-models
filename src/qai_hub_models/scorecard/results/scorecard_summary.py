# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, final

from qai_hub import JobType
from qai_hub_models_cli.proto import model_perf_pb2

from qai_hub_models import Precision
from qai_hub_models.configs.manifest_yaml import QAIHMModelManifest
from qai_hub_models.scorecard import (
    ScorecardDevice,
    ScorecardInferencePath,
)
from qai_hub_models.scorecard.execution_helpers import (
    get_enabled_paths_for_testing,
    get_profile_parameterized_pytest_config,
)
from qai_hub_models.scorecard.internal_config_yaml import (
    QAIHMModelInternalConfig,
    model_perf_component_key,
)
from qai_hub_models.scorecard.params import (
    ScExportTestParams,
    ScJobParams,
    ScorecardPathT,
)
from qai_hub_models.scorecard.results.chipset_helpers import (
    get_supported_devices,
    sorted_chipsets,
)
from qai_hub_models.scorecard.results.scorecard_job import (
    CompileScorecardJob,
    InferenceScorecardJob,
    LinkScorecardJob,
    QuantizeScorecardJob,
)
from qai_hub_models.scorecard.results.yaml import (
    CompileScorecardJobYaml,
    InferenceScorecardJobYaml,
    LinkScorecardJobYaml,
    PrecompiledOnnxCompileScorecardJobYaml,
    PreQDQCompileScorecardJobYaml,
    QuantizeScorecardJobYaml,
)
from qai_hub_models.scorecard.static.model_config import ScorecardModelConfig
from qai_hub_models.scorecard.static.model_exec import (
    get_static_model_test_parameterizations,
)
from qai_hub_models.utils._perf_helpers import MIXED_PRECISIONS, PerfKey, update_entry
from qai_hub_models.utils._platform_helpers import platform_devices
from qai_hub_models.utils.export.result import ComponentGroup
from qai_hub_models.utils.qai_hub_helpers import get_htp_num_cores

# Maximum acceptable inference time (milliseconds).
# Above this inference time, a model will not be published.
MAX_ACCEPTABLE_INFERENCE_TIME_MS = 4000


@final
@dataclass
class ScorecardJobSummary(Generic[ScorecardPathT]):
    """
    Stores job in scorecard along with its prerequisite jobs.
    When all jobs are set, a single instance of this class is equivalent to a row in the final csv produced in the scorecard results.

    Each row of the table corresponds to a (model + component + graph name + runtime + precision + device).
    Each row has a unique profile / inference job, but prerequisite jobs may be shared between rows.
    """

    params: ScJobParams[ScorecardPathT]
    pre_qdq_onnx_compile_job: CompileScorecardJob | None = None
    quantize_job: QuantizeScorecardJob | None = None
    compile_job: CompileScorecardJob | None = None
    link_job: LinkScorecardJob | None = None
    # precompiled_qnn_onnx only: the compile job that wraps link_job's output in ONNX.
    precompiled_onnx_compile_job: CompileScorecardJob | None = None
    inference_job: InferenceScorecardJob | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.params.path, ScorecardInferencePath):
            raise TypeError(
                "Only profile scorecard paths are supported for run summaries."
            )
        if self.params.device is None:
            raise ValueError("A device must be defined for a run summary.")

    def __hash__(self) -> int:
        return hash(self.params.inference_job_id)

    @staticmethod
    def from_params(
        params: ScJobParams,
        pre_qdq_jobs: PreQDQCompileScorecardJobYaml | None,
        quantize_jobs: QuantizeScorecardJobYaml | None,
        compile_jobs: CompileScorecardJobYaml | None,
        link_jobs: LinkScorecardJobYaml | None,
        precompiled_onnx_compile_jobs: PrecompiledOnnxCompileScorecardJobYaml | None,
        inference_jobs: InferenceScorecardJobYaml | None,
    ) -> ScorecardJobSummary:
        """
        Using the given job parameters, load all relevant cached jobs.
        If any YAML is None, the corresponding job type is not loaded (resolved to None).
        """
        return ScorecardJobSummary(
            params=params,
            pre_qdq_onnx_compile_job=pre_qdq_jobs.get_job(params)
            if (pre_qdq_jobs and params.has_quantize_job)
            else None,
            quantize_job=quantize_jobs.get_job(params)
            if (quantize_jobs and params.has_quantize_job)
            else None,
            compile_job=compile_jobs.get_job(params)
            if (compile_jobs and params.has_compile_job)
            else None,
            link_job=link_jobs.get_job(params)
            if (link_jobs and params.has_link_job)
            else None,
            precompiled_onnx_compile_job=precompiled_onnx_compile_jobs.get_job(params)
            if (
                precompiled_onnx_compile_jobs
                and params.has_precompiled_onnx_compile_job
            )
            else None,
            inference_job=inference_jobs.get_job(params)
            if (inference_jobs and params.has_inference_job)
            else None,
        )

    def add_to_perf(
        self: ScorecardJobSummary[ScorecardInferencePath],
        perf: model_perf_pb2.ModelPerf,
        include_failures: bool = False,
    ) -> None:
        """Add the inference job for this export test to the given ModelPerf proto."""
        params = self.params
        assert params.precision is not None
        assert params.device is not None

        inference_job = self.inference_job
        if not include_failures and (not inference_job or not inference_job.success):
            return

        component_id = model_perf_component_key(params.model_id, params.component)
        if params.component is None and params.graph_name is not None:
            component_id = f"{component_id} ({params.graph_name})"
        # A mixed-precision model doesn't say what precision each component uses,
        # so read it from the component's quantize job. Float components have none.
        component_precision: Precision | None = None
        if params.precision in MIXED_PRECISIONS:
            component_precision = (
                Precision.from_quantize_job(self.quantize_job.job)
                if self.quantize_job is not None
                else Precision.float
            )

        details = (
            inference_job.performance_metrics
            if inference_job
            else model_perf_pb2.ModelPerf.PerformanceDetails(
                profile_job=model_perf_pb2.ModelPerf.ProfileJob(status="Failed")
            )
        )
        key = PerfKey(
            params.precision, component_id, params.device, params.path.runtime
        )
        entry = key.stamp(details)
        if entry.HasField("metrics") and entry.metrics.layer_counts.npu > 0:
            # Without a link step, the core count rides on the inference job.
            options_job = self.link_job if self.link_job is not None else inference_job
            assert options_job is not None
            entry.metrics.htp_core_count = get_htp_num_cores(options_job.job.options)
        update_entry(perf, entry, component_precision=component_precision)


@final
@dataclass
class ScorecardExportTestSummary:
    """
    Stores all jobs that run as a part of a single export test.
    A "single export test" is equal to a user running the export script (one model + runtime + precision + device).
    """

    params: ScExportTestParams[ScorecardInferencePath]
    job_summaries: list[ScorecardJobSummary[ScorecardInferencePath]]

    @staticmethod
    def from_params(
        params: ScExportTestParams[ScorecardInferencePath],
        pre_qdq_jobs: PreQDQCompileScorecardJobYaml | None,
        quantize_jobs: QuantizeScorecardJobYaml | None,
        compile_jobs: CompileScorecardJobYaml | None,
        link_jobs: LinkScorecardJobYaml | None,
        inference_jobs: InferenceScorecardJobYaml | None,
    ) -> ScorecardExportTestSummary:
        """
        Using the given job parameters, load all relevant cached jobs.
        If any YAML is None, the corresponding job type is not loaded (resolved to None).
        """
        # Shares compile_jobs' mapping, and is built once so its job cache is too.
        precompiled_onnx_compile_jobs = (
            PrecompiledOnnxCompileScorecardJobYaml(
                compile_jobs.mapping, compile_jobs.path
            )
            if compile_jobs
            else None
        )
        return ScorecardExportTestSummary(
            params,
            [
                ScorecardJobSummary.from_params(
                    pp,
                    pre_qdq_jobs,
                    quantize_jobs,
                    compile_jobs,
                    link_jobs,
                    precompiled_onnx_compile_jobs,
                    inference_jobs,
                )
                for pp in params.all_inference_job_params
            ],
        )

    @property
    def has_any_job(self) -> bool:
        """Whether any job was recorded for this export test; False if it never ran."""
        return any(
            job is not None
            for s in self.job_summaries
            for job in (
                s.pre_qdq_onnx_compile_job,
                s.quantize_job,
                s.compile_job,
                s.link_job,
                s.precompiled_onnx_compile_job,
                s.inference_job,
            )
        )

    def get_failure_reason(self) -> str | None:
        """Returns the reason this export test failed, or None if it succeeded."""
        too_slow_jobs: list[str] = []
        failing_jobs: list[str] = []
        has_missing_inference_job: bool = False
        for summary in self.job_summaries:
            if inference_job := summary.inference_job:
                if not inference_job.success:
                    failing_jobs.append(inference_job.job_id)
                elif (
                    inference_job.inference_time_milliseconds
                    > MAX_ACCEPTABLE_INFERENCE_TIME_MS
                ):
                    too_slow_jobs.append(inference_job.job_id)
                continue
            if self.params.expects_inference_job(summary.params.component):
                has_missing_inference_job = True

            if summary.precompiled_onnx_compile_job:
                if not summary.precompiled_onnx_compile_job.success:
                    failing_jobs.append(summary.precompiled_onnx_compile_job.job_id)
                continue

            if summary.link_job:
                if not summary.link_job.success:
                    failing_jobs.append(summary.link_job.job_id)
                continue

            if summary.compile_job:
                if not summary.compile_job.success:
                    failing_jobs.append(summary.compile_job.job_id)
                continue

            if summary.quantize_job:
                if not summary.quantize_job.success:
                    failing_jobs.append(summary.quantize_job.job_id)
                continue

            if summary.pre_qdq_onnx_compile_job:
                if not summary.pre_qdq_onnx_compile_job.success:
                    failing_jobs.append(summary.pre_qdq_onnx_compile_job.job_id)
                continue

        if failing_jobs:
            return "Failing jobs: " + " ".join(failing_jobs)
        if has_missing_inference_job:
            return "Some expected inference jobs were missing."
        if too_slow_jobs:
            return f"Inference jobs slower than {MAX_ACCEPTABLE_INFERENCE_TIME_MS}ms: {' '.join(too_slow_jobs)}"
        return None

    @property
    def expected_inference_job_summaries(
        self,
    ) -> list[ScorecardJobSummary[ScorecardInferencePath]]:
        """The job summaries whose component is expected to have a inference job."""
        return [
            x
            for x in self.job_summaries
            if self.params.expects_inference_job(x.params.component)
        ]

    @property
    def has_inference_job_failure(self) -> bool:
        """Returns true if any inference job failed or any expected inference job is missing in the job cache for this export test."""
        return any(
            x.inference_job is None or not x.inference_job.success
            for x in self.expected_inference_job_summaries
        )

    def add_to_perf(
        self, perf: model_perf_pb2.ModelPerf, include_failures: bool = False
    ) -> None:
        """Add all inference jobs from this export test to the given ModelPerf proto."""
        assert self.params.device
        if not include_failures and self.has_inference_job_failure:
            return

        summaries = self.expected_inference_job_summaries
        if not summaries:
            return

        for summary in summaries:
            summary.add_to_perf(perf, include_failures)

        new_chipsets: set[str] = set()
        if self.params.device.available_in_hub:
            new_chipsets.update(
                self.params.device.supported_chipsets_for_paths([self.params.path])
            )
        elif device_details := platform_devices(include_similar_devices=True).get(
            self.params.device.reference_device_name
        ):
            new_chipsets.add(device_details.chipset)

        supported_chipsets = set(perf.supported_chipsets)
        if new_chipsets - supported_chipsets:
            chips = supported_chipsets.union(new_chipsets)
            perf.supported_chipsets[:] = sorted_chipsets(chips)
            perf.supported_devices[:] = [str(d) for d in get_supported_devices(chips)]


@dataclass
class ModelTestConfig:
    """Stores what tests would have run for that model. We use that information to collect test results."""

    model_id: str
    component_names: list[str] | None
    graph_names: list[str] | None
    component_graph_names: ComponentGroup[list[str]] | None

    # Components the generated test_profile actually profiles. Narrower than
    # component_names for hybrid LLMs, whose backbone parts are measured end-to-end;
    # counting those as expected profile jobs would mark every export test failed.
    profile_component_names: list[str] | None

    inference_tests: list[tuple[Precision, ScorecardInferencePath, ScorecardDevice]]
    enabled_paths: dict[Precision, list[ScorecardInferencePath]]

    @staticmethod
    def from_recipe_model(
        manifest: QAIHMModelManifest,
        component_names: list[str] | None = None,
        graph_names: list[str] | None = None,
        component_graph_names: ComponentGroup[list[str]] | None = None,
    ) -> ModelTestConfig:
        """Load the test configuration for the given PyTorch recipe model."""
        assert manifest.id is not None
        model_id = manifest.id

        # Get enabled test paths for this model
        model_supported_paths = manifest.get_supported_paths_for_testing(
            only_include_passing=False
        )
        model_passing_paths = manifest.get_supported_paths_for_testing(
            only_include_passing=True
        )
        enabled_paths = get_enabled_paths_for_testing(
            model_id,
            model_supported_paths,
            model_passing_paths,
            ScorecardInferencePath,
            manifest.can_use_quantize_job,
        )

        scorecard_config = QAIHMModelInternalConfig.from_model(model_id)

        # is_llm must match what the generated test_profile ran with, or the scope
        # computed here covers devices the model never profiles on.
        is_llm = scorecard_config.is_llm
        inference_tests = get_profile_parameterized_pytest_config(
            model_id,
            model_supported_paths,
            model_passing_paths,
            manifest.can_use_quantize_job,
            is_llm=is_llm,
        )

        standalone_components = scorecard_config.standalone_components
        profile_component_names = component_names
        if standalone_components and component_names is not None:
            profile_component_names = [
                c for c in component_names if c in standalone_components
            ]

        return ModelTestConfig(
            model_id=model_id,
            component_names=component_names,
            graph_names=graph_names,
            component_graph_names=component_graph_names,
            profile_component_names=profile_component_names,
            inference_tests=inference_tests,
            enabled_paths=enabled_paths,
        )

    @staticmethod
    def from_static_model(
        model_info: ScorecardModelConfig,
    ) -> ModelTestConfig:
        """Load the test configuration for the given static model."""
        inference_tests = get_static_model_test_parameterizations(
            model_info.id,
            JobType.INFERENCE,
            ScorecardInferencePath,
            model_info.precision,
            model_info.devices,
            model_info.enabled_profile_runtimes,
        )
        return ModelTestConfig(
            model_id=model_info.id,
            component_names=None,
            component_graph_names=None,
            graph_names=None,
            profile_component_names=None,
            inference_tests=inference_tests,
            enabled_paths={},
        )

    def get_all_export_params(self) -> list[ScExportTestParams]:
        """Get the list of export tests that would run given this test configuration."""
        return [
            ScExportTestParams(
                self.model_id,
                pp[1],
                pp[0],
                pp[2],
                self.component_names,
                self.graph_names,
                self.component_graph_names,
                profile_component_names=self.profile_component_names,
            )
            for pp in self.inference_tests
        ]

    def get_all_export_test_summaries(
        self,
        pre_qdq_jobs: PreQDQCompileScorecardJobYaml | None,
        quantize_jobs: QuantizeScorecardJobYaml | None,
        compile_jobs: CompileScorecardJobYaml | None,
        link_jobs: LinkScorecardJobYaml | None,
        inference_jobs: InferenceScorecardJobYaml | None,
    ) -> list[ScorecardExportTestSummary]:
        """Get the set of export tests that would run given this test configuration, and load all cached jobs that apply to those tests."""
        return [
            ScorecardExportTestSummary.from_params(
                pp,
                pre_qdq_jobs,
                quantize_jobs,
                compile_jobs,
                link_jobs,
                inference_jobs,
            )
            for pp in self.get_all_export_params()
        ]
