#!/usr/bin/env python3
# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

"""
Lists the models a release adds and removes, for the release notes.

Compares the models the previous release actually shipped against the models
published at this checkout (before tagging) or in a published release (after it),
so models that were merged but not published are never listed as new.

Usage:
    python -m qai_hub_models.scripts.compare_released_models --previous 0.68.0
    python -m qai_hub_models.scripts.compare_released_models --previous 0.68.0 \
        --release 0.69.0 --check-website --output released_models.json --summary summary.txt
    python -m qai_hub_models.scripts.compare_released_models --latest --check-website
"""

from __future__ import annotations

import argparse
from pathlib import Path

import requests
from jinja2 import Environment, FileSystemLoader
from qai_hub_models_cli.args import parse_version_arg
from qai_hub_models_cli.proto_helpers.release_manifest import get_release_manifest
from qai_hub_models_cli.versions import get_published_versions

from qai_hub_models._version import __version__
from qai_hub_models.scorecard.model_info import WebsiteModelInfo
from qai_hub_models.utils.base_config import BaseQAIHMConfig
from qai_hub_models.utils.path_helpers import MODEL_IDS

WEBSITE_MODEL_URL = "https://aihub.qualcomm.com/models/{model_id}"
TEMPLATES_DIR = Path(__file__).parent / "templates"

_env = Environment(
    loader=FileSystemLoader(TEMPLATES_DIR),
    keep_trailing_newline=True,
    trim_blocks=True,
    lstrip_blocks=True,
)


class ReleaseModel(BaseQAIHMConfig):
    id: str
    name: str
    status: str | None = None
    # HTTP status of the model's website page, when --check-website is set.
    website_status: int | None = None
    website_ok: bool | None = None


class ReleasedModelsDiff(BaseQAIHMConfig):
    previous_version: str
    release_version: str
    new: list[ReleaseModel]
    removed: list[ReleaseModel]
    # In the repo but not published, so they must stay out of the release notes.
    unpublished: list[ReleaseModel]


def _released_models(version: str) -> dict[str, str]:
    manifest = get_release_manifest(parse_version_arg(version))
    return {entry.id: entry.display_name for entry in manifest.models}


def compare_released_models(
    previous_version: str, release_version: str | None = None
) -> ReleasedModelsDiff:
    previous = _released_models(previous_version)
    infos = {model_id: WebsiteModelInfo.from_model(model_id) for model_id in MODEL_IDS}
    published = (
        _released_models(release_version)
        if release_version
        else {
            model_id: info.manifest.name or model_id
            for model_id, info in infos.items()
            if info.is_published
        }
    )
    return ReleasedModelsDiff(
        previous_version=previous_version,
        release_version=release_version or __version__,
        new=[
            ReleaseModel(id=model_id, name=name)
            for model_id, name in sorted(published.items())
            if model_id not in previous
        ],
        removed=[
            ReleaseModel(id=model_id, name=name)
            for model_id, name in sorted(previous.items())
            if model_id not in published
        ],
        unpublished=[
            ReleaseModel(
                id=model_id,
                name=info.manifest.name or model_id,
                status=info.internal.status.value,
            )
            for model_id, info in sorted(infos.items())
            if not info.is_published
            and model_id not in published
            and model_id not in previous
        ],
    )


def check_website(diff: ReleasedModelsDiff) -> None:
    """New models need a live model page; removed models should no longer have one."""
    for models, expected_status in ((diff.new, 200), (diff.removed, 404)):
        for model in models:
            try:
                model.website_status = requests.get(
                    WEBSITE_MODEL_URL.format(model_id=model.id), timeout=60
                ).status_code
            except requests.RequestException:
                model.website_status = None
            model.website_ok = model.website_status == expected_status


def render_summary(diff: ReleasedModelsDiff) -> str:
    return _env.get_template("released_models_summary.j2").render(
        diff=diff, website_model_url=WEBSITE_MODEL_URL
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    versions = parser.add_mutually_exclusive_group(required=True)
    versions.add_argument(
        "--previous",
        type=parse_version_arg,
        help="The previous release to compare against, e.g. 0.68.0.",
    )
    versions.add_argument(
        "--latest",
        action="store_true",
        help="Compare the latest release on PyPI against the one before it.",
    )
    parser.add_argument(
        "--release",
        type=parse_version_arg,
        help="A published release to check, e.g. 0.69.0. Defaults to the models "
        "published at this checkout.",
    )
    parser.add_argument(
        "--check-website",
        action="store_true",
        help="Check that new models have a website page and removed models don't. "
        "The site shows the latest release, so only check the latest release.",
    )
    parser.add_argument("--output", type=Path, help="Write the comparison as JSON.")
    parser.add_argument("--summary", type=Path, help="Write the summary text.")
    args = parser.parse_args()

    if args.latest:
        release, previous = [
            v for v in get_published_versions(force_refresh=True) if not v.is_prerelease
        ][:2]
        diff = compare_released_models(str(previous), str(release))
    else:
        diff = compare_released_models(
            str(args.previous), args.release and str(args.release)
        )
    if args.check_website:
        check_website(diff)

    summary = render_summary(diff)
    print(summary)
    if args.output:
        diff.to_json(args.output)
    if args.summary:
        args.summary.write_text(summary)


if __name__ == "__main__":
    main()
