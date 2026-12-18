# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from qai_hub_models_cli.proto.model_numerics_pb2 import ModelNumerics
from qai_hub_models_cli.proto.shared.range_pb2 import DoubleRange

from qai_hub_models import Precision, TargetRuntime
from qai_hub_models.configs.numerics_benchmark import NumericsAccuracyBenchmark
from qai_hub_models.scorecard.device import ScorecardDevice
from qai_hub_models.scorecard.path_profile import ScorecardInferencePath
from qai_hub_models.scorecard.results.numerics_diff import NumericsDiff
from qai_hub_models.scorecard.utils.testing_async_utils import (
    get_accuracy_metadata_columns,
)
from qai_hub_models.utils._numerics_helpers import (
    DeviceMetric,
    NumericsMetric,
    device_metric_for,
    get_numerics_yaml_path,
    read_numerics_yaml,
)

# Runtimes whose perf is published for several compute units. Accuracy is only
# ever evaluated on NPU, so without recording that, the website would show an
# NPU-measured score under the runtime's CPU/GPU options too.
MULTI_COMPUTE_UNIT_RUNTIMES = frozenset({TargetRuntime.GENIEX_LLAMACPP})
EVALUATED_COMPUTE_UNIT = "npu"


class AccuracyMetadata(NamedTuple):
    dataset_name: str
    dataset_link: str
    split_description: str
    metric_name: str
    # An empty box in accuracy.csv is parsed as None. Mypy does not catch
    # this when we type metric_unit as "str", so we pick "str | None".
    metric_unit: str | None
    metric_description: str
    metric_min: float | None
    metric_max: float | None
    metric_threshold: float | None
    # None for accuracy.csv rows written before this column existed.
    metric_higher_is_better: bool | None
    num_samples: int


def _parse_bool(value: object) -> bool | None:
    """Parse a CSV bool. pandas yields np.bool_ or the strings "True"/"False"."""
    text = str(value).strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    return None


def _extract_metadata(df: pd.DataFrame) -> AccuracyMetadata | str:
    values_dict = {}
    for column_name in get_accuracy_metadata_columns():
        column_values = df[column_name].unique()
        if len(column_values) != 1:
            return f"Expected exactly one column value for field {column_name}, got {column_values.tolist()}."

        value = column_values[0]
        if isinstance(value, float) and np.isnan(value):
            value = None
        if column_name in ["metric_min", "metric_max", "metric_threshold"]:
            value = float(value) if value is not None else None
        elif column_name == "metric_higher_is_better":
            # bool(value) is wrong here — bool("False") is True.
            value = _parse_bool(value) if value is not None else None
        values_dict[column_name] = value
    return AccuracyMetadata(**values_dict)


def create_numerics_struct(
    model_name: str,
    accuracy_df: pd.DataFrame,
    chipset_registry: dict[str, ScorecardDevice],
    benchmark: NumericsAccuracyBenchmark | None = None,
    threshold_override: float | None = None,
) -> ModelNumerics | None:
    model_df = accuracy_df[accuracy_df.model_id == model_name]
    if model_df.empty:
        print(f"Model {model_name} has no accuracy data. Skipping.")
        return None
    final_data: list[NumericsMetric] = []
    for _, metric_df in model_df.groupby("metric_name"):
        device_metrics: list[DeviceMetric] = []
        accuracy_metadata_or_error = _extract_metadata(metric_df)
        if isinstance(accuracy_metadata_or_error, str):
            print(
                f"Incomplete metadata for model {model_name}: {accuracy_metadata_or_error}"
            )
            return None
        accuracy_metadata = accuracy_metadata_or_error

        if pd.isna(metric_df["Torch Accuracy"]).any():
            print(
                f"Model {model_name} is missing torch accuracy for some rows. Skipping.",
            )
            return None
        if len(metric_df["Torch Accuracy"].unique()) != 1:
            print(
                f"Unexpected duplicate values for torch accuracy for model {model_name}. Skipping.",
            )
            return None
        torch_accuracy = metric_df["Torch Accuracy"].unique()[0]
        for chipset in metric_df.chipset.unique():
            chipset_df = metric_df[metric_df.chipset == chipset]
            device = chipset_registry[chipset]
            for _, row in chipset_df.iterrows():
                device_accuracy = row["Device Accuracy"]
                if pd.isna(device_accuracy):
                    continue
                precision = Precision.parse(row.precision)
                try:
                    path = ScorecardInferencePath(row.runtime)
                except ValueError:
                    continue  # retired path from an older scorecard
                if not path.is_published:
                    continue
                device_metric = device_metric_for(precision, device, path.runtime)
                device_metric.partial_metric = float(device_accuracy)
                if path.runtime in MULTI_COMPUTE_UNIT_RUNTIMES:
                    device_metric.compute_unit = EVALUATED_COMPUTE_UNIT
                device_metrics.append(device_metric)

        # Include benchmark value if the benchmark matches this metric
        bm_value: float | None = None
        if (
            benchmark
            and benchmark.dataset_name == accuracy_metadata.dataset_name
            and benchmark.metric_name == accuracy_metadata.metric_name
            and benchmark.unit == (accuracy_metadata.metric_unit or "")
        ):
            bm_value = benchmark.value

        final_data.append(
            NumericsMetric(
                dataset_name=accuracy_metadata.dataset_name,
                dataset_link=accuracy_metadata.dataset_link or "",
                dataset_split_description=accuracy_metadata.split_description,
                metric_name=accuracy_metadata.metric_name,
                metric_description=accuracy_metadata.metric_description,
                metric_unit=accuracy_metadata.metric_unit or "",
                metric_range=DoubleRange(
                    min=accuracy_metadata.metric_min,
                    max=accuracy_metadata.metric_max,
                ),
                metric_enablement_threshold=(
                    threshold_override
                    if threshold_override is not None
                    else accuracy_metadata.metric_threshold
                ),
                higher_is_better=(
                    accuracy_metadata.metric_higher_is_better is not False
                ),
                benchmark_value=bm_value,
                num_partial_samples=int(accuracy_metadata.num_samples),
                partial_torch_metric=torch_accuracy,
                device_metrics=device_metrics,
            )
        )
    if len(final_data) == 0:
        print(f"Model {model_name} has no torch metric present. Skipping")
        return None
    return ModelNumerics(metrics=final_data)


def create_numerics_yaml(
    model_name: str,
    accuracy_df: pd.DataFrame,
    chipset_registry: dict[str, ScorecardDevice],
    numerics_diff: NumericsDiff | None = None,
    benchmark: NumericsAccuracyBenchmark | None = None,
    threshold_override: float | None = None,
) -> ModelNumerics | None:
    existing_struct = read_numerics_yaml(
        get_numerics_yaml_path(model_name), create_empty_if_no_file=True
    )
    numerics_struct = create_numerics_struct(
        model_name,
        accuracy_df,
        chipset_registry,
        benchmark=benchmark,
        threshold_override=threshold_override,
    )
    if numerics_diff is not None:
        model_df = accuracy_df[
            (accuracy_df.model_id == model_name) & accuracy_df["Sim Accuracy"].notna()
        ]
        for _, row in model_df.iterrows():
            key = (
                model_name,
                row.dataset_name,
                row.metric_name,
                Precision.parse(row.precision),
            )
            numerics_diff.sim_accuracies[key] = float(row["Sim Accuracy"])
        numerics_diff.update_summary(
            model_name, existing_struct, numerics_struct, benchmark=benchmark
        )
    return numerics_struct or None


def get_chipset_registry() -> dict[str, ScorecardDevice]:
    # cs_universal shares cs_8_elite's chipset; exclude so cs_8_elite wins.
    return {
        device.chipset: device
        for device in ScorecardDevice.all_devices(include_universal=False)
    }
