# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Helpers for ``ModelReleaseAssets`` protos, keyed on (precision, chipset, path)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias

from packaging.version import Version
from pydantic import PlainSerializer, PlainValidator
from qai_hub_models_cli.proto.model_release_assets_pb2 import ModelReleaseAssets
from qai_hub_models_cli.proto_helpers._common import (
    proto_from_dict,
    proto_to_dict,
    write_proto_yaml,
)

from qai_hub_models import Precision
from qai_hub_models.configs.proto_helpers import (
    precision_from_proto,
    precision_to_proto,
    runtime_from_proto,
    runtime_to_proto,
)
from qai_hub_models.scorecard import ScorecardInferencePath
from qai_hub_models.scorecard.device import compute_peer_chipsets
from qai_hub_models.utils.asset_loaders import ASSET_CONFIG
from qai_hub_models.utils.aws import QAIHM_PRIVATE_S3_BUCKET, get_s3_url
from qai_hub_models.utils.path_helpers import QAIHM_MODELS_ROOT

AssetDetails: TypeAlias = ModelReleaseAssets.AssetDetails
AssetKey: TypeAlias = tuple[Precision, str | None, ScorecardInferencePath]

# llama.cpp assets are GGUF urls a human types in; nothing regenerates them, so
# a scoped drop that removed one would lose it permanently (see bc87e013f4).
NEVER_DROPPED = frozenset({ScorecardInferencePath.GENIEX_LLAMACPP})

EPHEMERAL_S3_PREFIX = "ephemeral_test_assets/"


def asset_key(asset: AssetDetails) -> AssetKey:
    return (
        precision_from_proto(asset.precision),
        asset.chipset if asset.HasField("chipset") else None,
        ScorecardInferencePath.from_runtime(runtime_from_proto(asset.runtime)),
    )


def iter_assets(
    assets: ModelReleaseAssets,
) -> Iterator[tuple[AssetKey, AssetDetails]]:
    for asset in assets.assets:
        yield asset_key(asset), asset


def has_ephemeral_s3_keys(assets: ModelReleaseAssets) -> bool:
    """
    Whether any asset's s3_key sits under the auto-purged ephemeral prefix.

    Ephemeral assets are pruned by S3 lifecycle after 7 days; canonical assets
    live under ``pre_release_assets/``. Per-model release-assets.yaml files must
    only contain canonical entries.
    """
    return any(
        a.HasField("s3_key") and a.s3_key.startswith(EPHEMERAL_S3_PREFIX)
        for a in assets.assets
    )


def add_asset(
    assets: ModelReleaseAssets,
    details: AssetDetails,
    precision: Precision,
    chipset: str | None,
    path: ScorecardInferencePath,
) -> None:
    """Add (or replace) the asset at (precision, chipset, path); key fields on ``details`` are overwritten."""
    key = (precision, chipset or None, path)
    entry = next((a for a in assets.assets if asset_key(a) == key), None)
    if entry is None:
        entry = assets.assets.add()
    if entry is not details:
        entry.CopyFrom(details)
    entry.precision = precision_to_proto(precision)
    entry.runtime = runtime_to_proto(path.runtime)
    if chipset:
        entry.chipset = chipset
    else:
        entry.ClearField("chipset")


def get_asset(
    assets: ModelReleaseAssets,
    precision: Precision,
    chipset: str | None,
    path: ScorecardInferencePath,
) -> AssetDetails | None:
    key = (precision, chipset or None, path)
    return next((a for k, a in iter_assets(assets) if k == key), None)


def drop_entries_in_scope(
    assets: ModelReleaseAssets,
    scope: set[AssetKey],
) -> None:
    """
    Delete every asset whose (precision, chipset, path) key is in scope.

    Paths in NEVER_DROPPED are exempt: they are hand-authored source data
    living in a generated file, so no run may delete one.
    """
    keep = [
        a for k, a in iter_assets(assets) if k[2] in NEVER_DROPPED or k not in scope
    ]
    kept = [AssetDetails.FromString(a.SerializeToString()) for a in keep]
    del assets.assets[:]
    assets.assets.extend(kept)


def merge_assets(dst: ModelReleaseAssets, other: ModelReleaseAssets) -> None:
    """Fold *other* into *dst*, with other's entries taking precedence on collision."""
    for (precision, chipset, path), asset in iter_assets(other):
        add_asset(dst, asset, precision, chipset, path)


def add_peer_chipset_assets(assets: ModelReleaseAssets) -> None:
    """
    Copy each chipset's assets onto its interchangeable compute peers.

    Peers share one uploaded artifact, so the copy keeps the source's s3_key.
    A peer that already has assets for a precision is left alone.
    """
    present = {(p, c) for (p, c, _), _a in iter_assets(assets) if c}
    peer_sources: dict[tuple[Precision, str], str] = {}
    for precision, chipset in sorted(present, key=lambda pc: (str(pc[0]), pc[1])):
        for peer in compute_peer_chipsets(chipset) - {chipset}:
            if (precision, peer) not in present:
                peer_sources.setdefault((precision, peer), chipset)
    for (precision, peer), source_chipset in peer_sources.items():
        for (p, c, _), asset in list(iter_assets(assets)):
            if p == precision and c == source_chipset:
                peer_asset = assets.assets.add()
                peer_asset.CopyFrom(asset)
                peer_asset.chipset = peer


def write_release_assets_yaml(
    assets: ModelReleaseAssets, path: str | os.PathLike
) -> bool:
    """Write ``assets`` as YAML, or delete any file at ``path`` if there are none. Returns whether it wrote."""
    if assets.aihm_version or assets.model_id:
        raise ValueError(
            "Refusing to write a published release-assets proto to a committed file."
        )
    path = Path(path)
    if not assets.assets:
        path.unlink(missing_ok=True)
        return False
    out = ModelReleaseAssets()
    out.CopyFrom(assets)
    out.assets.sort(key=lambda a: (a.precision, a.chipset, a.runtime))
    write_proto_yaml(out, path)
    return True


def resolve_download_url(
    asset: AssetDetails, model_id: str, resolve: Version | Literal["private"]
) -> str:
    """
    The download URL for one asset; empty if it has none.

    An asset's own ``download_url`` wins. Otherwise a ``Version`` gives that
    version's public release URL and ``"private"`` gives the ``s3://`` URL of its
    ``s3_key``.
    """
    if asset.download_url:
        return asset.download_url
    if resolve == "private":
        if asset.HasField("s3_key"):
            return get_s3_url(QAIHM_PRIVATE_S3_BUCKET, asset.s3_key)
        return ""
    return ASSET_CONFIG.get_release_asset_url(
        model_id,
        str(resolve),
        runtime_from_proto(asset.runtime),
        precision_from_proto(asset.precision),
        asset.chipset if asset.HasField("chipset") else None,
    )


def published_release_assets(
    assets: ModelReleaseAssets,
    model_id: str,
    resolve: Version | Literal["private"],
) -> ModelReleaseAssets:
    """
    The published form of ``assets``. Never modifies ``assets``.

    Every asset gets a resolved ``download_url`` and no ``s3_key``; assets with no
    URL are dropped. ``aihm_version`` is set when ``resolve`` is a ``Version``.
    """
    out = ModelReleaseAssets(model_id=model_id)
    if isinstance(resolve, Version):
        out.aihm_version = str(resolve)
    for asset in assets.assets:
        url = resolve_download_url(asset, model_id, resolve)
        if not url:
            continue
        entry = out.assets.add()
        entry.CopyFrom(asset)
        entry.download_url = url
        entry.ClearField("s3_key")
    return out


def write_model_release_assets(assets: ModelReleaseAssets, model_id: str) -> Path:
    out = QAIHM_MODELS_ROOT / model_id / "release-assets.yaml"
    write_release_assets_yaml(assets, out)
    return out


def _validate(value: Any) -> ModelReleaseAssets:
    if isinstance(value, ModelReleaseAssets):
        return value
    return proto_from_dict(value, ModelReleaseAssets)


# Pydantic field type: a ModelReleaseAssets proto that round-trips as its dict form.
ModelReleaseAssetsField = Annotated[
    ModelReleaseAssets,
    PlainValidator(_validate),
    PlainSerializer(proto_to_dict, return_type=dict[str, Any]),
]
