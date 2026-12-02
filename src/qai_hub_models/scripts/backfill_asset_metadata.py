# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""
Backfill ``<asset>_metadata.{json,proto}`` for assets uploaded without them.

For each release asset of the selected models (one shard of N), this reads only the
bundled ``metadata.json`` out of the private zip (S3 ranged reads, so the
multi-hundred-MB zip is never downloaded), uploads the JSON + proto next to the zip in the private bucket, and copies them
beside the released asset in the public bucket for ``--version``.
"""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from google.protobuf import json_format
from mypy_boto3_s3.service_resource import Bucket
from qai_hub_models_cli.proto.model_metadata_pb2 import ModelMetadata
from qai_hub_models_cli.proto_helpers._common import write_proto, write_proto_json
from qai_hub_models_cli.proto_helpers.model_metadata import (
    METADATA_JSON_SUFFIX,
    METADATA_PROTO_SUFFIX,
    metadata_url_for_asset,
)

from qai_hub_models.configs.manifest_yaml import QAIHMModelManifest
from qai_hub_models.core.configs import get_model_release_assets
from qai_hub_models.scorecard.envvars import EnabledModelsEnvvar, SpecialModelSetting
from qai_hub_models.scorecard.static.list_models import (
    validate_and_split_enabled_models,
)
from qai_hub_models.scripts.publish_release_assets import (
    METADATA_SUFFIXES,
    _copy_to_public,
)
from qai_hub_models.utils._release_asset_helpers import iter_assets
from qai_hub_models.utils.asset_loaders import ASSET_CONFIG
from qai_hub_models.utils.aws import (
    QAIHM_PRIVATE_S3_BUCKET,
    QAIHM_PUBLIC_S3_BUCKET,
    get_qaihm_s3,
    s3_file_exists,
    s3_multipart_upload,
)
from qai_hub_models.utils.version_helpers import QAIHMVersion

BUNDLED_METADATA_FILENAME = "metadata.json"
READ_BUFFER_SIZE = 256 * 1024
MAX_METADATA_BYTES = 50 * 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    EnabledModelsEnvvar.add_arg(parser, {SpecialModelSetting.PYTORCH})
    parser.add_argument("--version", default="0.68.0", help="Release to publish to.")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate private metadata even if it exists. Public copies never overwrite.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="List what would be done; write nothing."
    )
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")
    return args


def shard_models(model_ids: set[str], num_shards: int, shard_index: int) -> list[str]:
    """Deterministic round-robin split of the sorted model IDs."""
    return sorted(model_ids)[shard_index::num_shards]


class S3RangeReader(io.RawIOBase):
    """Seekable read-only file over an S3 object, fetched with ranged GETs."""

    def __init__(self, bucket: Bucket, key: str) -> None:
        self._client = bucket.meta.client
        self._bucket = bucket.name
        self._key = key
        self._size: int = self._client.head_object(Bucket=self._bucket, Key=key)[
            "ContentLength"
        ]
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        else:
            self._pos = self._size + offset
        self._pos = max(0, self._pos)
        return self._pos

    def readinto(self, buffer: Any) -> int:
        end = min(self._pos + len(buffer), self._size) - 1
        if self._pos > end:
            return 0
        body = self._client.get_object(
            Bucket=self._bucket, Key=self._key, Range=f"bytes={self._pos}-{end}"
        )["Body"].read()
        buffer[: len(body)] = body
        self._pos += len(body)
        return len(body)


def read_bundled_metadata(bucket: Bucket, key: str) -> ModelMetadata:
    """Read only the metadata.json member of the zip at s3://bucket/key."""
    # Buffered so zipfile's small reads (index, headers) become few, larger GETs.
    reader = io.BufferedReader(S3RangeReader(bucket, key), buffer_size=READ_BUFFER_SIZE)
    with zipfile.ZipFile(reader) as zf:
        matches = [
            info
            for info in zf.infolist()
            if len(Path(info.filename).parts) <= 2
            and Path(info.filename).name == BUNDLED_METADATA_FILENAME
        ]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected exactly one {BUNDLED_METADATA_FILENAME} in s3://{bucket.name}/{key}, "
                f"found {len(matches)}."
            )
        if matches[0].file_size > MAX_METADATA_BYTES:
            raise ValueError(f"{matches[0].filename} is unexpectedly large.")
        content = zf.read(matches[0]).decode()

    metadata = json_format.Parse(content, ModelMetadata())
    # Matches the scorecard upload, which leaves aihm_version unset.
    metadata.aihm_version = ""
    return metadata


def write_metadata_files(
    metadata: ModelMetadata, out_dir: Path, asset_name: str
) -> list[Path]:
    """Write the JSON + proto forms of metadata beside where asset_name would be."""
    json_file = out_dir / metadata_url_for_asset(asset_name, METADATA_JSON_SUFFIX)
    proto_file = out_dir / metadata_url_for_asset(asset_name, METADATA_PROTO_SUFFIX)
    write_proto_json(metadata, json_file)
    write_proto(proto_file, metadata)
    return [json_file, proto_file]


def main() -> int:
    args = parse_args()
    version = QAIHMVersion.tag_from_string(args.version)

    pytorch_models, _ = validate_and_split_enabled_models(args.models)
    my_models = shard_models(pytorch_models, args.num_shards, args.shard_index)
    print(
        f"Shard {args.shard_index}/{args.num_shards}: {len(my_models)} of "
        f"{len(pytorch_models)} models"
    )

    private_s3 = get_qaihm_s3(QAIHM_PRIVATE_S3_BUCKET)[0]
    public_s3 = get_qaihm_s3(QAIHM_PUBLIC_S3_BUCKET)[0]

    failures: list[str] = []
    for model_id in my_models:
        try:
            backfill_model(
                private_s3, public_s3, version, model_id, args.force, args.dry_run
            )
        except Exception as e:  # noqa: PERF203
            print(f"FAILED {model_id}: {e}")
            failures.append(model_id)

    if failures:
        print(f"Failed models ({len(failures)}): {', '.join(failures)}")
        return 1
    return 0


def backfill_model(
    private_s3: Bucket,
    public_s3: Bucket,
    version: str,
    model_id: str,
    force: bool,
    dry_run: bool,
) -> None:
    """Backfill metadata for every release asset of one model."""
    if QAIHMModelManifest.from_model(model_id).restrict_model_sharing:
        print(f"{model_id} SKIPPED; restrict_model_sharing is set")
        return

    # Peer chipsets share one s3_key, so each zip is processed once and
    # copied to every public destination that points at it.
    public_keys_by_s3_key: dict[str, list[str]] = {}
    for (precision, chipset, sc_path), details in iter_assets(
        get_model_release_assets(model_id)
    ):
        if not sc_path.is_published or not details.HasField("s3_key"):
            continue
        public_key = ASSET_CONFIG.get_release_asset_s3_key(
            version=version,
            model_id=model_id,
            runtime=sc_path.runtime,
            precision=precision,
            chipset=chipset,
        )
        public_keys_by_s3_key.setdefault(details.s3_key, []).append(public_key)

    print(f"{model_id}: {len(public_keys_by_s3_key)} assets")
    for s3_key, public_keys in public_keys_by_s3_key.items():
        private_metadata_keys = [
            metadata_url_for_asset(s3_key, suffix) for suffix in METADATA_SUFFIXES
        ]
        have_private = all(s3_file_exists(private_s3, k) for k in private_metadata_keys)

        if dry_run:
            print(
                f"    DRY RUN: {s3_key} -> {public_keys} (private exists: {have_private})"
            )
            continue

        if force or not have_private:
            metadata = read_bundled_metadata(private_s3, s3_key)
            with tempfile.TemporaryDirectory() as tmpdir:
                for local_file in write_metadata_files(
                    metadata, Path(tmpdir), Path(s3_key).name
                ):
                    s3_multipart_upload(
                        bucket=private_s3,
                        key=str(Path(s3_key).parent / local_file.name),
                        local_file_path=local_file,
                        disable_progress=True,
                    )

        for public_key in public_keys:
            for suffix in METADATA_SUFFIXES:
                _copy_to_public(
                    private_s3,
                    public_s3,
                    metadata_url_for_asset(s3_key, suffix),
                    metadata_url_for_asset(public_key, suffix),
                    replace_existing=False,
                )


if __name__ == "__main__":
    sys.exit(main())
