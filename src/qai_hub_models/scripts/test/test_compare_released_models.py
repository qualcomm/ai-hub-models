# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from types import SimpleNamespace

import pytest
import requests

from qai_hub_models.configs._info_yaml_enums import MODEL_STATUS
from qai_hub_models.scorecard.model_info import WebsiteModelInfo
from qai_hub_models.scripts import compare_released_models


@pytest.fixture
def v068_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """The v0.67.0 -> v0.68.0 release, where the old folder diff got the notes wrong."""
    previous = [("resnet50", "ResNet50"), ("foot_track_net", "Person-Foot-Detection")]
    statuses = {
        "resnet50": MODEL_STATUS.PUBLISHED,
        # Was pending in 0.67.0 and published in 0.68.0, in a folder that already existed.
        "pipertts_en_amy": MODEL_STATUS.PUBLISHED,
        # Demoted in 0.68.0.
        "foot_track_net": MODEL_STATUS.PENDING,
        # A new folder in 0.68.0 that wasn't published yet.
        "igev_plusplus": MODEL_STATUS.PENDING,
    }
    monkeypatch.setattr(
        compare_released_models,
        "get_release_manifest",
        lambda version: SimpleNamespace(
            models=[SimpleNamespace(id=i, display_name=n) for i, n in previous]
        ),
    )
    monkeypatch.setattr(compare_released_models, "MODEL_IDS", sorted(statuses))
    monkeypatch.setattr(
        WebsiteModelInfo,
        "from_model",
        lambda model_id: SimpleNamespace(
            manifest=SimpleNamespace(name=model_id.upper()),
            internal=SimpleNamespace(status=statuses[model_id]),
            is_published=statuses[model_id] is MODEL_STATUS.PUBLISHED,
        ),
    )


@pytest.mark.usefixtures("v068_release")
def test_release_notes_list_only_what_the_release_ships() -> None:
    diff = compare_released_models.compare_released_models("0.67.0")

    assert [m.id for m in diff.new] == ["pipertts_en_amy"]
    assert [m.id for m in diff.removed] == ["foot_track_net"]
    # Merged, but must not be announced as a new model.
    assert [(m.id, m.status) for m in diff.unpublished] == [
        ("igev_plusplus", MODEL_STATUS.PENDING.value)
    ]


@pytest.mark.usefixtures("v068_release")
def test_website_check_flags_missing_and_stale_model_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Neither page reflects the release yet: no page for the new model, and the
    # removed model's page is still up.
    monkeypatch.setattr(
        requests,
        "get",
        lambda url, timeout: SimpleNamespace(
            status_code=404 if "piper" in url else 200
        ),
    )
    diff = compare_released_models.compare_released_models("0.67.0")

    compare_released_models.check_website(diff)

    assert [(m.id, m.website_ok) for m in diff.new + diff.removed] == [
        ("pipertts_en_amy", False),
        ("foot_track_net", False),
    ]
    summary = compare_released_models.render_summary(diff)
    assert (
        "`pipertts_en_amy` (PIPERTTS_EN_AMY) :warning: no website page yet" in summary
    )
    assert (
        "`foot_track_net` (Person-Foot-Detection) :warning: website page is still live"
        in summary
    )
