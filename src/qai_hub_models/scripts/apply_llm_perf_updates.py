# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Merge LLM perf.yaml update logs from every runtime into the checkout.

Each perf job (genie, geniex) emits a JSON-lines log with two record kinds
(see templates/llm/perf_collection.py): a "scope" line per bucket the run
intended to measure, and a "metric" line per measurement it produced. This
script drops every in-scope bucket and re-adds only the measured ones, so a
device that failed loses its row rather than keeping stale numbers.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from filelock import FileLock

from qai_hub_models import Precision
from qai_hub_models.configs.tool_versions import ToolVersions
from qai_hub_models.core.configs import get_model_perf, get_model_release_assets
from qai_hub_models.models.templates.llm.perf_collection import update_perf_yaml
from qai_hub_models.scorecard.device import DEFAULT_QDC_DEVICE, ScorecardDevice
from qai_hub_models.scorecard.internal_config_yaml import model_perf_component_key
from qai_hub_models.scorecard.path_profile import ScorecardInferencePath
from qai_hub_models.utils._perf_helpers import (
    apply_compute_peer_chipsets,
    apply_similar_devices,
    drop_entries_in_scope,
    perf_is_empty,
    write_model_perf,
)
from qai_hub_models.utils._platform_helpers import load_similar_devices
from qai_hub_models.utils._release_asset_helpers import (
    NEVER_DROPPED,
    AssetKey,
    iter_assets,
    write_model_release_assets,
)
from qai_hub_models.utils._release_asset_helpers import (
    drop_entries_in_scope as drop_assets_in_scope,
)
from qai_hub_models.utils.path_helpers import QAIHM_MODELS_ROOT

# Genie runs on DEFAULT_QDC_DEVICE and nowhere else, so that one job decides
# whether a precision's release assets are trustworthy at all. gemma_4_e4b_it is
# measured beyond it, so one failure says nothing about its other assets.
# Remove once gemma4 runs on genie: qcom-ai-hub/tetracode#20995
ASSET_REMOVAL_EXEMPT_MODELS = frozenset({"gemma_4_e4b_it"})


def _load_updates_file(path: Path) -> list[dict]:
    """Load one JSON-lines updates file (one update dict per line)."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def collect_updates(paths: list[Path]) -> list[dict]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.rglob("*.jsonl")))
        elif p.exists():
            files.append(p)
        else:
            print(f"Updates file {p} does not exist; skipping.")

    updates: list[dict] = []
    for f in files:
        entries = _load_updates_file(f)
        print(f"Loaded {len(entries)} updates from {f}")
        updates.extend(entries)
    return updates


def _drop_release_assets(model_id: str, precision: Precision) -> set[str]:
    """Remove every droppable asset for one precision. Returns runtimes removed."""
    assets = get_model_release_assets(model_id)
    scope: set[AssetKey] = {
        key for key, _ in iter_assets(assets) if key[0] == precision
    }
    removed = {
        runtime.name for (_, _, runtime) in scope if runtime not in NEVER_DROPPED
    }
    if not removed:
        return set()
    drop_assets_in_scope(assets, scope)
    write_model_release_assets(assets, model_id)
    return removed


def _scope_key(
    u: dict,
) -> tuple[str, Precision, ScorecardInferencePath, ScorecardDevice]:
    return (
        u["model_id"],
        Precision.parse(u["precision"]),
        ScorecardInferencePath(u["profile_path"]),
        ScorecardDevice.get(u["device_name"], return_unregistered=True),
    )


def apply_updates(updates: list[dict]) -> int:
    if not updates:
        print("No perf updates to apply; nothing to do.")
        return 0

    metrics = [u for u in updates if u.get("kind", "metric") == "metric"]

    # Scope is the matrix this run intended to measure, not what it managed to
    # measure, so an in-scope device that failed is dropped and never re-added.
    # Matches the non-LLM writer, which scopes from ModelTestConfig.inference_tests.
    # Metrics imply intent, covering logs written before scope records existed.
    scope_by_model: dict[
        str, set[tuple[Precision, ScorecardInferencePath, ScorecardDevice]]
    ] = defaultdict(set)
    for u in updates:
        model_id, precision, path, device = _scope_key(u)
        scope_by_model[model_id].add((precision, path, device))

    for model_id, scope in scope_by_model.items():
        perf_path = QAIHM_MODELS_ROOT / model_id / "perf.yaml"
        if not perf_path.exists():
            continue
        with FileLock(f"{perf_path}.lock"):
            perf = get_model_perf(model_id)
            # This writer only ever produces the consolidated backbone entry (see
            # _update_perf_yaml_locked). Anything else in this perf.yaml is a standalone
            # component owned by the scorecard, which runs earlier in the same workflow.
            backbone = model_perf_component_key(model_id, None)
            perf_scope = {
                (precision, path.runtime, device)
                for precision, path, device in scope
                if path.is_published
            }
            drop_entries_in_scope(perf, perf_scope, only_components={backbone})
            write_model_perf(perf, model_id)

    for u in metrics:
        update_perf_yaml(
            model_id=u["model_id"],
            device_name=u["device_name"],
            precision=Precision.parse(u["precision"]),
            context_length=u["context_length"],
            tps=u["tps"],
            prefill_tps=u["prefill_tps"],
            profile_path=ScorecardInferencePath(u["profile_path"]),
            desired_compute_unit=u["desired_compute_unit"],
            tool_versions=ToolVersions(**u["tool_versions"])
            if u.get("tool_versions")
            else None,
        )

    similar_devices_mapping = load_similar_devices()
    for model_id in scope_by_model:
        perf = get_model_perf(model_id)
        if perf_is_empty(perf):
            continue
        apply_similar_devices(perf, similar_devices_mapping)
        apply_compute_peer_chipsets(perf)
        write_model_perf(perf, model_id)

    measured = {_scope_key(u) for u in metrics}
    intended = {(model_id, *t) for model_id, s in scope_by_model.items() for t in s}

    for model_id, precision in sorted(
        {
            (m, p)
            for (m, p, path, device) in intended - measured
            if path is ScorecardInferencePath.GENIE and device == DEFAULT_QDC_DEVICE
        },
        key=lambda k: (k[0], str(k[1])),
    ):
        if model_id in ASSET_REMOVAL_EXEMPT_MODELS:
            print(
                f"{model_id}: genie failed on {DEFAULT_QDC_DEVICE.name} at "
                f"{precision}; exempt, keeping its release assets."
            )
            continue
        if removed := _drop_release_assets(model_id, precision):
            print(
                f"{model_id}: genie failed on {DEFAULT_QDC_DEVICE.name} at "
                f"{precision}; removed {', '.join(sorted(removed))} assets."
            )

    print(
        f"Applied {len(metrics)} perf metrics across {len(scope_by_model)} models; "
        f"{len(intended - measured)} in-scope buckets reported nothing and were removed."
    )
    for model_id in sorted(scope_by_model):
        print(f"  {model_id}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "paths",
        nargs="+",
        help="Perf updates files and/or directories to scan for *.jsonl.",
    )
    args = ap.parse_args()
    return apply_updates(collect_updates([Path(p) for p in args.paths]))


if __name__ == "__main__":
    raise SystemExit(main())
