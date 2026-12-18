# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""
Helpers for ``ModelNumerics`` protos, keyed on (device, precision, runtime).

``ModelNumerics.metrics`` holds one ``NumericsMetric`` per (dataset, metric), each
with a flat list of ``DeviceNumericsMetrics``.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple, TypeAlias

from qai_hub_models_cli.proto.model_numerics_pb2 import ModelNumerics
from qai_hub_models_cli.proto_helpers._common import read_proto_yaml, write_proto_yaml

from qai_hub_models import Precision, TargetRuntime
from qai_hub_models.configs.proto_helpers import (
    precision_from_proto,
    precision_to_proto,
    runtime_from_proto,
    runtime_to_proto,
)
from qai_hub_models.scorecard.device import ScorecardDevice
from qai_hub_models.utils.path_helpers import QAIHM_MODELS_ROOT

NumericsMetric: TypeAlias = ModelNumerics.NumericsMetric
DeviceMetric: TypeAlias = ModelNumerics.NumericsMetric.DeviceNumericsMetrics
DeviceMetricIndex: TypeAlias = dict[
    ScorecardDevice, dict[Precision, dict[TargetRuntime, DeviceMetric]]
]


class NumericsKey(NamedTuple):
    """Identifies a device metric within a numerics metric."""

    precision: Precision
    device: ScorecardDevice
    runtime: TargetRuntime


def get_numerics_yaml_path(model_id: str) -> Path:
    return QAIHM_MODELS_ROOT / model_id / "numerics.yaml"


def numerics_is_empty(numerics: ModelNumerics) -> bool:
    return not numerics.metrics


def copy_numerics(numerics: ModelNumerics) -> ModelNumerics:
    out = ModelNumerics()
    out.CopyFrom(numerics)
    return out


def higher_is_better(metric: NumericsMetric) -> bool:
    """Whether a larger metric is better; unset means True."""
    return metric.higher_is_better if metric.HasField("higher_is_better") else True


def metric_range_bounds(metric: NumericsMetric) -> tuple[float | None, float | None]:
    """The (min, max) of a metric's range; unset bounds are None."""
    rng = metric.metric_range
    return (
        rng.min if rng.HasField("min") else None,
        rng.max if rng.HasField("max") else None,
    )


def device_metric_index(metric: NumericsMetric) -> DeviceMetricIndex:
    """
    Group a metric's device metrics by device, precision and runtime.

    Entries are live. Insertion order is (device, precision, runtime) name order.
    """
    devices: dict[str, ScorecardDevice] = {}
    rows: list[tuple[ScorecardDevice, Precision, TargetRuntime, DeviceMetric]] = []
    for dm in metric.device_metrics:
        if dm.device not in devices:
            devices[dm.device] = ScorecardDevice.parse(dm.device)
        rows.append(
            (
                devices[dm.device],
                precision_from_proto(dm.precision),
                runtime_from_proto(dm.runtime),
                dm,
            )
        )
    rows.sort(key=lambda r: (str(r[0]), str(r[1]), r[2].value))
    index: DeviceMetricIndex = {}
    for device, precision, runtime, dm in rows:
        index.setdefault(device, {}).setdefault(precision, {})[runtime] = dm
    return index


def _set_device_metrics(metric: NumericsMetric, rows: list[DeviceMetric]) -> None:
    """Replace a metric's device metrics with copies of ``rows`` (which may alias them)."""
    copies = []
    for row in rows:
        row_copy = DeviceMetric()
        row_copy.CopyFrom(row)
        copies.append(row_copy)
    del metric.device_metrics[:]
    metric.device_metrics.extend(copies)


def drop_device_metrics(
    numerics: ModelNumerics, should_drop: Callable[[NumericsKey], bool]
) -> None:
    """Delete every device metric whose key makes ``should_drop`` True, then any metric left with none."""
    survivors: list[NumericsMetric] = []
    for metric in numerics.metrics:
        devices: dict[str, ScorecardDevice] = {}
        kept: list[DeviceMetric] = []
        for dm in metric.device_metrics:
            if dm.device not in devices:
                devices[dm.device] = ScorecardDevice.parse(dm.device)
            key = NumericsKey(
                precision_from_proto(dm.precision),
                devices[dm.device],
                runtime_from_proto(dm.runtime),
            )
            if not should_drop(key):
                kept.append(dm)
        if kept:
            _set_device_metrics(metric, kept)
            survivors.append(metric)

    copies = []
    for metric in survivors:
        metric_copy = NumericsMetric()
        metric_copy.CopyFrom(metric)
        copies.append(metric_copy)
    del numerics.metrics[:]
    numerics.metrics.extend(copies)


def drop_entries_in_scope(
    numerics: ModelNumerics,
    scope: set[tuple[Precision, TargetRuntime, ScorecardDevice]],
) -> None:
    """Delete every device metric whose (precision, runtime, device) key is in scope."""
    drop_device_metrics(
        numerics, lambda key: (key.precision, key.runtime, key.device) in scope
    )


def merge_numerics(committed: ModelNumerics, fresh: ModelNumerics) -> ModelNumerics:
    """
    Merge fresh (this run's) numerics into the committed (pre-scope-drop) numerics.

    Metrics are keyed by (dataset_name, metric_name, metric_unit). Fresh wins at the
    (device, precision, runtime) grain; committed entries the fresh metric doesn't
    cover are folded in; committed-only metrics are preserved.
    """

    def metric_key(m: NumericsMetric) -> tuple[str, str, str]:
        return (m.dataset_name, m.metric_name, m.metric_unit)

    def row_key(dm: DeviceMetric) -> tuple[str, int, int]:
        return (dm.device, dm.precision, dm.runtime)

    committed_by_key = {metric_key(m): m for m in committed.metrics}
    merged = ModelNumerics()
    seen: set[tuple[str, str, str]] = set()
    for fresh_metric in fresh.metrics:
        k = metric_key(fresh_metric)
        seen.add(k)
        out = merged.metrics.add()
        out.CopyFrom(fresh_metric)
        if (prev := committed_by_key.get(k)) is not None:
            covered = {row_key(dm) for dm in out.device_metrics}
            out.device_metrics.extend(
                dm for dm in prev.device_metrics if row_key(dm) not in covered
            )
    for k, prev in committed_by_key.items():
        if k not in seen:
            merged.metrics.add().CopyFrom(prev)
    return merged


def read_numerics_yaml(
    path: str | os.PathLike, create_empty_if_no_file: bool = False
) -> ModelNumerics:
    """Read a numerics.yaml, which is the YAML form of a ``ModelNumerics`` proto."""
    if create_empty_if_no_file and (
        not os.path.exists(path) or os.path.getsize(path) == 0
    ):
        return ModelNumerics()
    return read_proto_yaml(path, ModelNumerics)


def write_numerics_yaml(numerics: ModelNumerics, path: str | os.PathLike) -> bool:
    """
    Write ``numerics`` to ``path`` as the YAML form of a ``ModelNumerics`` proto.

    Device metrics are sorted so regenerated files have a stable order. If there
    are no metrics, any existing file at ``path`` is deleted instead.

    Parameters
    ----------
    numerics
        The numerics to write.
    path
        Where to write the file.

    Returns
    -------
    written : bool
        True if the file was written.
    """
    path = Path(path)
    if numerics_is_empty(numerics):
        path.unlink(missing_ok=True)
        return False
    out = copy_numerics(numerics)
    out.ClearField("aihm_version")
    out.ClearField("model_id")
    for metric in out.metrics:
        metric.device_metrics.sort(
            key=lambda d: (d.device, d.precision, d.runtime, d.compute_unit)
        )
    write_proto_yaml(out, path)
    return True


def write_model_numerics(numerics: ModelNumerics, model_id: str) -> Path:
    out = get_numerics_yaml_path(model_id)
    write_numerics_yaml(numerics, out)
    return out


def device_metric_for(
    precision: Precision, device: ScorecardDevice, runtime: TargetRuntime
) -> DeviceMetric:
    """An empty device metric stamped with its identifying fields."""
    return DeviceMetric(
        device=str(device),
        precision=precision_to_proto(precision),
        runtime=runtime_to_proto(runtime),
    )
