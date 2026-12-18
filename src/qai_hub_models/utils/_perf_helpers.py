# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""
Helpers for ``ModelPerf`` protos, keyed on (precision, component, device, runtime).

``ModelPerf.performance_metrics`` is a flat list of ``PerformanceDetails`` entries.
"""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Callable, Iterable
from functools import cache
from pathlib import Path
from typing import NamedTuple, TypeAlias

from qai_hub_models_cli.proto.model_perf_pb2 import ModelPerf
from qai_hub_models_cli.proto_helpers._common import read_proto_yaml, write_proto_yaml

from qai_hub_models import Precision, TargetRuntime
from qai_hub_models.configs.proto_helpers import (
    precision_from_proto,
    precision_to_proto,
    runtime_from_proto,
    runtime_to_proto,
)
from qai_hub_models.core.configs import get_model_release_assets
from qai_hub_models.scorecard.device import ScorecardDevice, compute_peer_chipsets
from qai_hub_models.scorecard.results.chipset_helpers import (
    get_supported_devices,
    sorted_chipsets,
)
from qai_hub_models.utils._platform_helpers import load_similar_devices_raw
from qai_hub_models.utils.path_helpers import QAIHM_MODELS_ROOT

PerfDetails: TypeAlias = ModelPerf.PerformanceDetails

MIXED_PRECISIONS = frozenset({Precision.mixed, Precision.mixed_with_float})


@cache
def _similar_device_names() -> frozenset[str]:
    """Names of "similar" (non-workbench) devices excluded from the published perf."""
    return frozenset(d.name for d in load_similar_devices_raw().devices)


def _entry_sort_key(entry: PerfDetails) -> tuple:
    return (entry.precision, entry.component, entry.device, entry.runtime)


class PerfKey(NamedTuple):
    """Identifies an entry of a model's perf data."""

    precision: Precision
    component: str
    device: ScorecardDevice
    runtime: TargetRuntime

    def stamp(self, details: PerfDetails) -> PerfDetails:
        """A copy of ``details`` with this key's fields set."""
        out = PerfDetails()
        out.CopyFrom(details)
        out.precision = precision_to_proto(self.precision)
        out.component = self.component
        out.device = str(self.device)
        out.runtime = runtime_to_proto(self.runtime)
        return out


def perf_key(details: PerfDetails) -> PerfKey:
    """The key an entry's own precision, component, device and runtime identify."""
    return PerfKey(
        precision_from_proto(details.precision),
        details.component,
        ScorecardDevice.parse(details.device),
        runtime_from_proto(details.runtime),
    )


def perf_entries(perf: ModelPerf) -> dict[PerfKey, PerfDetails]:
    """Every entry keyed by the ``PerfKey`` that identifies it; entries are live."""
    devices: dict[str, ScorecardDevice] = {}
    out: dict[PerfKey, PerfDetails] = {}
    for entry in perf.performance_metrics:
        if entry.device not in devices:
            devices[entry.device] = ScorecardDevice.parse(entry.device)
        key = PerfKey(
            precision_from_proto(entry.precision),
            entry.component,
            devices[entry.device],
            runtime_from_proto(entry.runtime),
        )
        out[key] = entry
    return out


def perf_is_empty(perf: ModelPerf) -> bool:
    return not (
        perf.supported_chipsets or perf.supported_devices or perf.performance_metrics
    )


def copy_perf(perf: ModelPerf) -> ModelPerf:
    out = ModelPerf()
    out.CopyFrom(perf)
    return out


def _set_entries(perf: ModelPerf, entries: Iterable[PerfDetails]) -> None:
    """Replace all entries with copies of ``entries`` (which may alias the current ones)."""
    copies = []
    for entry in entries:
        entry_copy = PerfDetails()
        entry_copy.CopyFrom(entry)
        copies.append(entry_copy)
    del perf.performance_metrics[:]
    perf.performance_metrics.extend(copies)


def drop_entries(perf: ModelPerf, should_drop: Callable[[PerfKey], bool]) -> None:
    """Delete every entry whose key makes ``should_drop`` return True."""
    _set_entries(perf, (e for k, e in perf_entries(perf).items() if not should_drop(k)))


def sort_entries(perf: ModelPerf) -> None:
    """Sort entries in place into the stable on-disk order."""
    perf.performance_metrics.sort(key=_entry_sort_key)


def has_component(perf: ModelPerf, precision: Precision, component: str) -> bool:
    proto_precision = precision_to_proto(precision)
    return any(
        e.precision == proto_precision and e.component == component
        for e in perf.performance_metrics
    )


def get_or_create_entry(perf: ModelPerf, key: PerfKey) -> PerfDetails:
    precision = precision_to_proto(key.precision)
    runtime = runtime_to_proto(key.runtime)
    device = str(key.device)
    for entry in perf.performance_metrics:
        if (
            entry.precision == precision
            and entry.component == key.component
            and entry.device == device
            and entry.runtime == runtime
        ):
            return entry
    return perf.performance_metrics.add(
        precision=precision, component=key.component, device=device, runtime=runtime
    )


def update_entry(
    perf: ModelPerf,
    details: PerfDetails,
    component_precision: Precision | None = None,
) -> PerfDetails:
    """
    Set the entry that ``details`` identifies to ``details``.

    The entry is identified by the precision, component, device and runtime set
    on ``details`` (see ``PerfKey.stamp``). Adds a new entry if there isn't one
    yet, otherwise replaces the existing one.

    Parameters
    ----------
    perf
        The perf to update.
    details
        The new contents of the entry, with its identifying fields set.
    component_precision
        The precision this component uses. Required for every component of a
        mixed-precision model (the model's precision alone doesn't say what each
        component uses), and must not be passed otherwise.

    Returns
    -------
    entry : PerfDetails
        The entry that was added or replaced.

    Raises
    ------
    ValueError
        If ``component_precision`` is missing for a mixed precision, or given for
        any other precision.
    """
    key = perf_key(details)
    is_mixed = key.precision in MIXED_PRECISIONS
    if is_mixed and component_precision is None:
        raise ValueError(
            f"component_precision is required for {key.precision} component {key.component}."
        )
    if not is_mixed and component_precision is not None:
        raise ValueError(
            f"component_precision is only allowed for mixed precisions, not {key.precision}."
        )
    entry = get_or_create_entry(perf, key)
    entry.CopyFrom(details)
    if component_precision is not None:
        entry.component_precision = precision_to_proto(component_precision)
    return entry


def drop_entries_in_scope(
    perf: ModelPerf,
    scope: set[tuple[Precision, TargetRuntime, ScorecardDevice]],
    only_components: set[str] | None = None,
) -> None:
    """
    Delete every entry whose (precision, runtime, device) key is in scope.

    Parameters
    ----------
    perf
        The perf to modify.
    scope
        The (precision, runtime, device) keys to drop.
    only_components
        Restrict the drop to these component names. A hybrid LLM's perf.yaml has two
        writers -- the QDC pipeline owns the consolidated backbone entry and the
        scorecard owns the standalone components -- and each must only clear its own,
        or whichever runs second deletes the other's results.
    """
    drop_entries(
        perf,
        lambda key: (key.precision, key.runtime, key.device) in scope
        and (only_components is None or key.component in only_components),
    )


def drop_entries_with_mismatched_aot(
    perf: ModelPerf,
    requires_aot_prepare: bool,
    only_components: set[str] | None = None,
) -> None:
    """
    Delete entries for runtimes the scorecard never tests given ``requires_aot_prepare``.

    The scoped merge preserves entries outside this run's scope, so flipping the
    flag would otherwise leave the old family's numbers in perf.yaml forever.
    Orchestrator runtimes are exempt: they are gated by ``orchestrator_runtimes``.

    Parameters
    ----------
    perf
        The perf to modify.
    requires_aot_prepare
        The model's manifest flag. If set, non-AOT entries are dropped; otherwise AOT entries are.
    only_components
        Restrict the drop to these component names (see ``drop_entries_in_scope``).
    """
    drop_entries(
        perf,
        lambda key: (only_components is None or key.component in only_components)
        and not key.runtime.is_orchestrator_runtime
        and key.runtime.is_aot_compiled != requires_aot_prepare,
    )


def drop_entries_for_excluded_devices(
    perf: ModelPerf, only_components: set[str] | None = None
) -> None:
    """
    Delete entries for devices removed from the scorecard sweep (``include_in_all=False``).

    The scoped merge never puts those devices in scope again, so their last
    numbers would otherwise ship in every release.

    Parameters
    ----------
    perf
        The perf to modify.
    only_components
        Restrict the drop to these component names (see ``drop_entries_in_scope``).
    """
    excluded = ScorecardDevice.excluded_devices()
    drop_entries(
        perf,
        lambda key: key.device in excluded
        and (only_components is None or key.component in only_components),
    )


def apply_similar_devices(
    perf: ModelPerf, mapping: dict[str, tuple[str, list[str]]]
) -> None:
    """
    Duplicate performance entries from supported devices to similar unsupported devices.

    Any pre-existing similar-device entry is overwritten from the first reference
    device that currently has results, so a re-run against a perf.yaml already
    populated by a prior call refreshes the borrowed metrics rather than leaving
    them frozen at the earlier values. This matters for the LLM pipeline, where
    apply_llm_perf_updates.py loads the committed perf.yaml before calling this.

    Parameters
    ----------
    perf
        The perf to modify.
    mapping
        Dict of unsupported_device_name -> (real_chipset, list of reference device names).
        The first reference device with results is used as the perf source.
        real_chipset is added to ``supported_chipsets`` whenever the similar
        device lands in ``supported_devices``.
    """
    groups: dict[tuple[int, str], list[PerfDetails]] = defaultdict(list)
    for entry in perf.performance_metrics:
        groups[(entry.precision, entry.component)].append(entry)

    new_entries: list[PerfDetails] = []
    for entries in groups.values():
        by_device: dict[str, list[PerfDetails]] = defaultdict(list)
        for entry in entries:
            by_device[entry.device].append(entry)

        result = {
            device: list(device_entries) for device, device_entries in by_device.items()
        }
        for unsupported_name, (_, reference_names) in mapping.items():
            for name in reference_names:
                if name not in by_device:
                    continue
                copies = []
                for entry in by_device[name]:
                    entry_copy = PerfDetails()
                    entry_copy.CopyFrom(entry)
                    entry_copy.device = unsupported_name
                    copies.append(entry_copy)
                result[unsupported_name] = copies
                break
        for device_entries in result.values():
            new_entries.extend(device_entries)
    _set_entries(perf, new_entries)

    reference_to_similar: dict[str, list[str]] = {}
    for unsupported_name, (_, reference_names) in mapping.items():
        for name in reference_names:
            reference_to_similar.setdefault(name, []).append(unsupported_name)

    existing_names = set(perf.supported_devices)
    new_devices: list[str] = []
    inserted: set[str] = set()
    for device in perf.supported_devices:
        new_devices.append(device)
        for unsupported_name in reference_to_similar.get(device, []):
            if (
                unsupported_name not in existing_names
                and unsupported_name not in inserted
            ):
                new_devices.append(unsupported_name)
                inserted.add(unsupported_name)
    perf.supported_devices[:] = new_devices

    # Every similar device in supported_devices contributes its chipset.
    present_similar = set(perf.supported_devices) & set(mapping)
    existing_chipsets = set(perf.supported_chipsets)
    new_chipsets = {
        mapping[name][0]
        for name in present_similar
        if mapping[name][0] not in existing_chipsets
    }
    if new_chipsets:
        perf.supported_chipsets[:] = sorted_chipsets(existing_chipsets | new_chipsets)


def apply_compute_peer_chipsets(perf: ModelPerf) -> None:
    """
    Credit interchangeable compute chipsets (see ``compute_peer_chipsets``).

    Additive only: devices already listed are kept, so QDC-only devices absent
    from the Hub device query survive. The non-LLM scorecard writer gets this
    from ``ScorecardDevice.extended_supported_chipsets``; the LLM pipeline needs
    it applied separately, and must not pick up that method's mobile proxying.
    """
    existing_chipsets = set(perf.supported_chipsets)
    peers = {c for chip in existing_chipsets for c in compute_peer_chipsets(chip)}
    if not (new_chipsets := peers - existing_chipsets):
        return

    perf.supported_chipsets[:] = sorted_chipsets(peers)
    existing_names = set(perf.supported_devices)
    # Appended rather than re-sorted: supported_devices may hold similar devices
    # that are absent from Hub, and sorting resolves each chipset through Hub.
    perf.supported_devices.extend(
        str(d)
        for d in get_supported_devices(new_chipsets)
        if str(d) not in existing_names
    )


def drop_chipsets_without_assets(perf: ModelPerf, model_id: str) -> None:
    """
    Drop claimed chipsets this model ships no context binary for.

    Subtractive only, and a no-op when the model publishes a universal
    asset: that one file runs on any chipset via CPU fallback, so its reach
    isn't enumerable from the asset list. Call before
    ``apply_similar_devices``, which re-adds the borrowed devices on top.

    Parameters
    ----------
    perf
        The perf to modify.
    model_id
        Model whose ``release-assets.yaml`` lists the published assets.
    """
    assets = get_model_release_assets(model_id)
    asset_chipsets: set[str] = set()
    for asset in assets.assets:
        if not asset.HasField("chipset"):
            return
        asset_chipsets |= compute_peer_chipsets(asset.chipset)
    if not asset_chipsets:
        return
    # Collection drops excluded devices' assets in a later step, so they can't back a claim.
    asset_chipsets -= ScorecardDevice.excluded_chipsets()

    supported_chipsets = set(perf.supported_chipsets) & asset_chipsets
    perf.supported_chipsets[:] = sorted_chipsets(supported_chipsets)
    perf.supported_devices[:] = [
        str(d) for d in get_supported_devices(supported_chipsets)
    ]


def published_perf(
    perf: ModelPerf,
    aihm_version: str,
    model_id: str,
    exclude_similar_devices: bool = True,
) -> ModelPerf:
    """
    A copy of ``perf`` stamped with the release version and model id.

    When *exclude_similar_devices* is True (default), "similar" devices
    (those from similar_devices.yaml, whose perf is borrowed from a reference
    device rather than measured) are dropped from both the entries and
    ``supported_devices``. Never modifies ``perf``.
    """
    out = copy_perf(perf)
    out.aihm_version = aihm_version
    out.model_id = model_id
    if exclude_similar_devices:
        similar = _similar_device_names()
        drop_entries(out, lambda key: str(key.device) in similar)
        out.supported_devices[:] = [
            d for d in out.supported_devices if d not in similar
        ]
    return out


def read_perf_yaml(
    path: str | os.PathLike, create_empty_if_no_file: bool = False
) -> ModelPerf:
    """Read a perf.yaml, which is the YAML form of a ``ModelPerf`` proto."""
    if create_empty_if_no_file and (
        not os.path.exists(path) or os.path.getsize(path) == 0
    ):
        return ModelPerf()
    return read_proto_yaml(path, ModelPerf)


def write_perf_yaml(perf: ModelPerf, path: str | os.PathLike) -> bool:
    """
    Write ``perf`` to ``path`` as the YAML form of a ``ModelPerf`` proto.

    Entries are sorted so regenerated files have a stable order. If ``perf``
    is empty, any existing file at ``path`` is deleted instead.

    Parameters
    ----------
    perf
        The perf to write.
    path
        Where to write the file.

    Returns
    -------
    written : bool
        True if the file was written.
    """
    path = Path(path)
    if perf_is_empty(perf):
        path.unlink(missing_ok=True)
        return False
    out = copy_perf(perf)
    for entry in out.performance_metrics:
        if not entry.tool_versions.ListFields():
            entry.ClearField("tool_versions")
    out.performance_metrics.sort(key=_entry_sort_key)
    write_proto_yaml(out, path)
    return True


def write_model_perf(perf: ModelPerf, model_id: str) -> Path:
    out = QAIHM_MODELS_ROOT / model_id / "perf.yaml"
    write_perf_yaml(perf, out)
    return out
