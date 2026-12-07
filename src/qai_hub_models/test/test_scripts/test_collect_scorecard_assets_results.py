# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest
from qai_hub_models_cli.proto.model_release_assets_pb2 import ModelReleaseAssets

from qai_hub_models import Precision, TargetRuntime
from qai_hub_models.configs.manifest_yaml import QAIHMModelManifest
from qai_hub_models.scorecard import ScorecardInferencePath
from qai_hub_models.scorecard.device import ScorecardDevice
from qai_hub_models.scorecard.results.scorecard_summary import ModelTestConfig
from qai_hub_models.scorecard.results.yaml import ScorecardAssetYaml
from qai_hub_models.scripts import collect_scorecard_assets_results as mod
from qai_hub_models.utils._release_asset_helpers import (
    AssetDetails,
    add_asset,
    add_peer_chipset_assets,
    drop_entries_in_scope,
    get_asset,
    iter_assets,
    merge_assets,
)


def _asset(s3_key: str | None = None, download_url: str | None = None) -> AssetDetails:
    return AssetDetails(s3_key=s3_key, download_url=download_url)


def _make_assets(entries: dict) -> ModelReleaseAssets:
    out = ModelReleaseAssets()
    for precision, kinds in entries.items():
        for path, asset in kinds.get("universal", {}).items():
            add_asset(out, asset, precision=precision, chipset=None, path=path)
        for chipset, path_map in kinds.get("chipset", {}).items():
            for path, asset in path_map.items():
                add_asset(out, asset, precision=precision, chipset=chipset, path=path)
    return out


def test_scoped_merge_preserves_out_of_scope_committed_entry() -> None:
    """A run scoped to (w4a16, snapdragon-8-elite, GENIE) must not touch a
    committed q4_0/GENIEX_LLAMACPP entry that was outside its scope.
    """
    committed = _make_assets(
        {
            Precision.q4_0: {
                "universal": {
                    ScorecardInferencePath.GENIEX_LLAMACPP: _asset(
                        download_url="https://hf/model.gguf"
                    ),
                },
            },
        }
    )
    scorecard = _make_assets(
        {
            Precision.w4a16: {
                "chipset": {
                    "qualcomm-snapdragon-8-elite": {
                        ScorecardInferencePath.GENIE: _asset(s3_key="s3/genie.zip"),
                    }
                }
            }
        }
    )
    scope: set[tuple[Precision, str | None, ScorecardInferencePath]] = {
        (
            Precision.w4a16,
            "qualcomm-snapdragon-8-elite",
            ScorecardInferencePath.GENIE,
        )
    }

    drop_entries_in_scope(committed, scope)
    merge_assets(committed, scorecard)

    kept = get_asset(
        committed,
        Precision.q4_0,
        chipset=None,
        path=ScorecardInferencePath.GENIEX_LLAMACPP,
    )
    assert kept is not None
    assert kept.download_url == "https://hf/model.gguf"
    assert not kept.HasField("s3_key")

    fresh = get_asset(
        committed,
        Precision.w4a16,
        chipset="qualcomm-snapdragon-8-elite",
        path=ScorecardInferencePath.GENIE,
    )
    assert fresh is not None and fresh.s3_key == "s3/genie.zip"


def test_scoped_merge_scorecard_wins_in_scope() -> None:
    """When the scorecard produces a fresh entry for a tuple in scope, it
    replaces the committed one after the drop+merge.
    """
    committed = _make_assets(
        {
            Precision.q4_0: {
                "universal": {
                    ScorecardInferencePath.GENIEX_LLAMACPP: _asset(
                        download_url="https://hf/old.gguf"
                    ),
                },
            },
        }
    )
    scorecard = _make_assets(
        {
            Precision.q4_0: {
                "universal": {
                    ScorecardInferencePath.GENIEX_LLAMACPP: _asset(
                        download_url="https://hf/new.gguf"
                    ),
                },
            },
        }
    )
    scope: set[tuple[Precision, str | None, ScorecardInferencePath]] = {
        (Precision.q4_0, None, ScorecardInferencePath.GENIEX_LLAMACPP)
    }

    drop_entries_in_scope(committed, scope)
    merge_assets(committed, scorecard)

    kept = get_asset(
        committed,
        Precision.q4_0,
        chipset=None,
        path=ScorecardInferencePath.GENIEX_LLAMACPP,
    )
    assert kept is not None
    assert kept.download_url == "https://hf/new.gguf"


def test_scoped_merge_drops_in_scope_when_run_produced_nothing() -> None:
    """An in-scope tuple with no replacement in the scorecard is removed --
    matches the prior overwrite semantics inside scope.
    """
    committed = _make_assets(
        {
            Precision.w4a16: {
                "chipset": {
                    "cs": {
                        ScorecardInferencePath.GENIE: _asset(s3_key="s3/old.zip"),
                    }
                }
            }
        }
    )
    scope: set[tuple[Precision, str | None, ScorecardInferencePath]] = {
        (Precision.w4a16, "cs", ScorecardInferencePath.GENIE)
    }

    drop_entries_in_scope(committed, scope)
    merge_assets(committed, ModelReleaseAssets())

    assert not committed.assets


@pytest.mark.parametrize("contents", ["", "models: {}\n"])
def test_empty_release_assets_yaml_updates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contents: str
) -> None:
    """An empty assets yaml means "no assets this run", not "drop everything".

    combine_split_artifacts always emits release-assets.yaml, so `models: {}`
    reaches this script whenever a sweep produced no export assets. Treating it
    as a result set would strip in-scope committed entries and commit that.
    """
    assets_yaml = tmp_path / "release-assets.yaml"
    assets_yaml.write_text(contents)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_scorecard_assets_results",
            "--models",
            "qwen3_0_6b",
            "--release-assets-yaml",
            str(assets_yaml),
        ],
    )

    with (
        mock.patch.object(mod, "drop_entries_in_scope") as drop,
        mock.patch.object(mod, "write_model_release_assets") as write,
    ):
        mod.main()

    drop.assert_not_called()
    write.assert_not_called()


def test_committed_genie_assets_stripped_when_geniex_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Genie is outside the default sweep, so committed Genie assets survive the
    scoped drop; a geniex_qairt failure must still strip them (gemma_4_e4b_it).
    """
    committed = _make_assets(
        {
            Precision.q4_0: {
                "universal": {
                    ScorecardInferencePath.GENIEX_LLAMACPP: _asset(
                        download_url="https://hf/model.gguf"
                    ),
                },
            },
            Precision.w4a16: {
                "chipset": {
                    "qualcomm-snapdragon-x-elite": {
                        ScorecardInferencePath.GENIE: _asset(s3_key="s3/genie.zip"),
                    }
                }
            },
        }
    )
    manifest = QAIHMModelManifest.from_model("gemma_4_e4b_it")
    manifest.disabled_paths.get_disable_reasons(
        Precision.w4a16, TargetRuntime.GENIEX_QAIRT
    ).scorecard_accuracy_failure = "too low"

    assets_yaml = tmp_path / "release-assets.yaml"
    ScorecardAssetYaml(models={"gemma_4_e4b_it": ModelReleaseAssets()}).to_yaml(
        assets_yaml
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_scorecard_assets_results",
            "--models",
            "gemma_4_e4b_it",
            "--release-assets-yaml",
            str(assets_yaml),
        ],
    )
    written: list[ModelReleaseAssets] = []

    def _capture(assets: ModelReleaseAssets, _model_id: str) -> Path:
        written.append(assets)
        return tmp_path / "out.yaml"

    monkeypatch.setattr(QAIHMModelManifest, "from_model", lambda _id: manifest)
    monkeypatch.setattr(mod, "get_model_release_assets", lambda *_a, **_k: committed)
    monkeypatch.setattr(mod, "write_model_release_assets", _capture)
    monkeypatch.setattr(mod, "_release_assets_scope", lambda *_a: set())
    monkeypatch.setattr(mod, "update_model_publish_status", lambda _m: False)

    mod.main()

    assert len(written) == 1
    assert {p for (p, _, _), _a in iter_assets(written[0])} == {Precision.q4_0}


@pytest.mark.parametrize(
    ("test_devices", "kept_chipsets"),
    [
        ("all", {"qualcomm-snapdragon-8gen1"}),
        ("all,cs_8_gen_3", {"qualcomm-snapdragon-8gen1", "qualcomm-snapdragon-8gen3"}),
    ],
)
def test_committed_assets_for_excluded_devices_are_dropped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    test_devices: str,
    kept_chipsets: set[str],
) -> None:
    """cs_8_gen_3 left the sweep (include_in_all=False), so it is never in scope and its
    committed 10/06 context binaries shipped in v0.68.0; only an explicit run keeps them.
    """
    binary = {ScorecardInferencePath.QNN_CONTEXT_BINARY: _asset(s3_key="s3/a.zip")}
    committed = _make_assets(
        {
            Precision.float: {
                "chipset": {
                    "qualcomm-snapdragon-8gen1": binary,
                    "qualcomm-snapdragon-8gen3": binary,
                }
            }
        }
    )
    assets_yaml = tmp_path / "release-assets.yaml"
    ScorecardAssetYaml(models={"whisper_tiny": ModelReleaseAssets()}).to_yaml(
        assets_yaml
    )
    monkeypatch.setenv("QAIHM_TEST_DEVICES", test_devices)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_scorecard_assets_results",
            "--models",
            "whisper_tiny",
            "--release-assets-yaml",
            str(assets_yaml),
        ],
    )
    written: list[ModelReleaseAssets] = []

    def _capture(assets: ModelReleaseAssets, _model_id: str) -> Path:
        written.append(assets)
        return tmp_path / "out.yaml"

    monkeypatch.setattr(mod, "get_model_release_assets", lambda *_a, **_k: committed)
    monkeypatch.setattr(mod, "write_model_release_assets", _capture)
    monkeypatch.setattr(mod, "_release_assets_scope", lambda *_a: set())
    monkeypatch.setattr(mod, "update_model_publish_status", lambda _m: False)

    mod.main()

    assert len(written) == 1
    assert {c for (_, c, _), _a in iter_assets(written[0])} == kept_chipsets


X_ELITE = "qualcomm-snapdragon-x-elite"
X_PLUS = "qualcomm-snapdragon-x-plus-8-core"


def test_add_peer_chipset_assets_copies_source_and_keeps_existing_peers() -> None:
    assets = _make_assets(
        {
            Precision.w4a16: {
                "chipset": {
                    X_ELITE: {ScorecardInferencePath.GENIE: _asset(s3_key="s3/e.zip")}
                }
            },
            Precision.w8a16: {
                "chipset": {
                    X_ELITE: {ScorecardInferencePath.GENIE: _asset(s3_key="s3/e8.zip")},
                    X_PLUS: {ScorecardInferencePath.GENIE: _asset(s3_key="s3/p8.zip")},
                }
            },
        }
    )

    add_peer_chipset_assets(assets)

    copied = get_asset(assets, Precision.w4a16, X_PLUS, ScorecardInferencePath.GENIE)
    assert copied is not None and copied.s3_key == "s3/e.zip"
    own = get_asset(assets, Precision.w8a16, X_PLUS, ScorecardInferencePath.GENIE)
    assert own is not None and own.s3_key == "s3/p8.zip"


def test_release_assets_scope_includes_compute_peers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = ScorecardDevice.get("cs_x_elite")
    monkeypatch.setattr(
        mod, "get_model_component_and_graph_names", lambda *_a: (None, None, None)
    )
    monkeypatch.setattr(
        ModelTestConfig,
        "from_recipe_model",
        lambda *_a: mock.Mock(
            inference_tests=[(Precision.w4a16, ScorecardInferencePath.GENIE, device)]
        ),
    )

    scope = mod._release_assets_scope(mock.Mock(id="m"), mock.Mock(), mock.Mock())

    assert {chipset for (_, chipset, _) in scope} == {X_ELITE, X_PLUS}
