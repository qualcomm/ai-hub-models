# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

from qai_hub_models._version import __version__ as qaihm_version
from qai_hub_models.configs.manifest_yaml import MODEL_STATUS, QAIHMModelManifest
from qai_hub_models.core.configs import get_model_release_assets
from qai_hub_models.scorecard.internal_config_yaml import QAIHMModelInternalConfig
from qai_hub_models.scripts.release_huggingface_model_cards import (
    HF_REPO_NAMES_TO_NEVER_DEPRECATE,
    release_hf_model_cards,
)
from qai_hub_models.scripts.utils.huggingface_model_card_helpers import (
    generate_hf_manifest,
)
from qai_hub_models.utils._release_asset_helpers import (
    iter_assets,
)
from qai_hub_models.utils.asset_loaders import load_json
from qai_hub_models.utils.path_helpers import MODEL_IDS, QAIHM_MODELS_ROOT

# Fake deprecated model name that doesn't exist in MODEL_IDS
FAKE_DEPRECATED_MODEL = "fake_deprecated_model_for_testing"
# Model from HF_REPO_NAMES_TO_NEVER_DEPRECATE that should be skipped
NEVER_DEPRECATE_MODEL = next(iter(HF_REPO_NAMES_TO_NEVER_DEPRECATE))


def test_generate_and_dry_run_release_hf_model_cards() -> None:
    """Test release_hf_model_cards generates model cards for multiple models in dry-run mode."""
    # Get all models
    model_ids = MODEL_IDS
    all_model_names = [
        QAIHMModelManifest.from_model(model_id).name for model_id in model_ids
    ]

    # Create mock HF models list that includes all real models plus a fake deprecated one
    mock_hf_models = [
        # All existing model names as if they were on Hugging Face
        # Leave out 1 model to simulate an un-published model.
        *[
            SimpleNamespace(id=f"qualcomm/{name}", tags=[])
            for name in all_model_names[:-1]
        ],
        # Fake deprecated model
        SimpleNamespace(id=f"qualcomm/{FAKE_DEPRECATED_MODEL}", tags=[]),
        # Model from HF_REPO_NAMES_TO_NEVER_DEPRECATE (should not be deprecated)
        SimpleNamespace(id=f"qualcomm/{NEVER_DEPRECATE_MODEL}", tags=[]),
    ]
    hf_list_models_patch = mock.patch(
        "qai_hub_models.scripts.release_huggingface_model_cards.HfApi.list_models",
        return_value=mock_hf_models,
    )

    with (
        hf_list_models_patch,
        TemporaryDirectory() as tmpdir,
    ):
        output_dir = Path(tmpdir)
        failed_models = release_hf_model_cards(
            model_list=model_ids,
            version="0.0.0",
            deprecate_removed_models=True,
            output_dir=output_dir,
            dry_run=True,
        )

        # Verify no models failed
        assert failed_models == [], f"Expected no failures, but got: {failed_models}"

        # Verify output for each model
        for model_id in model_ids:
            model_output_dir = output_dir / model_id
            if (
                QAIHMModelInternalConfig.from_model(model_id).status
                != MODEL_STATUS.PUBLISHED
            ):
                assert not model_output_dir.exists(), (
                    f"Expected non-published model {model_id} to be skipped, but {model_output_dir} exists"
                )
                continue
            assert model_output_dir.is_dir(), (
                f"Expected directory {model_output_dir} to exist"
            )
            assert (model_output_dir / "README.md").is_file(), (
                f"Expected {model_output_dir / 'README.md'} to exist"
            )
            assert (model_output_dir / "LICENSE").is_file(), (
                f"Expected {model_output_dir / 'LICENSE'} to exist"
            )

        # Verify deprecated model was processed
        deprecations_dir = output_dir / "deprecations"
        assert deprecations_dir.is_dir(), "Expected deprecations directory to exist"

        deprecated_model_dir = deprecations_dir / FAKE_DEPRECATED_MODEL
        assert deprecated_model_dir.is_dir(), (
            f"Expected deprecated model dir {deprecated_model_dir} to exist"
        )

        readme_path = deprecated_model_dir / "README.md"
        assert readme_path.is_file(), f"Expected {readme_path} to exist"

        readme_content = readme_path.read_text()
        assert "deprecated" in readme_content.lower(), (
            f"README.md for {FAKE_DEPRECATED_MODEL} should contain deprecation notice"
        )

        # Verify model from HF_REPO_NAMES_TO_NEVER_DEPRECATE was NOT deprecated
        never_deprecate_dir = deprecations_dir / NEVER_DEPRECATE_MODEL
        assert not never_deprecate_dir.exists(), (
            f"Model {NEVER_DEPRECATE_MODEL} should NOT be deprecated (in HF_REPO_NAMES_TO_NEVER_DEPRECATE)"
        )

        # Verify release_assets.json is created for models with release assets
        models_with_manifest = 0
        for model_id in model_ids:
            sc = QAIHMModelInternalConfig.from_model(model_id)
            if sc.status != MODEL_STATUS.PUBLISHED:
                continue
            manifest = sc.manifest
            release_assets = get_model_release_assets(model_id)

            model_output_dir = output_dir / model_id
            release_manifest_path = model_output_dir / "release_assets.json"

            # Models with release assets and no sharing restriction should have manifest
            if release_assets.assets and not manifest.restrict_model_sharing:
                assert release_manifest_path.is_file(), (
                    f"Expected {release_manifest_path} to exist for model {model_id}"
                )
                models_with_manifest += 1

                # Verify manifest structure
                release_manifest = load_json(release_manifest_path)
                assert "aihm_version" in release_manifest, (
                    "release_assets.json should have 'aihm_version' key"
                )
                assert release_manifest["assets"], (
                    "release_assets.json should list assets"
                )
                for asset_data in release_manifest["assets"]:
                    assert "download_url" in asset_data, (
                        f"Asset {asset_data['runtime']} should have 'download_url'"
                    )
                    assert "s3_key" not in asset_data
            # Models without release assets should not have manifest
            elif not release_assets.assets:
                assert not release_manifest_path.exists(), (
                    f"Model {model_id} has no release assets, should not have release_assets.json"
                )

        # Ensure we actually tested some models with manifests
        assert models_with_manifest > 0, (
            "Expected at least one model with release assets to verify release_assets.json"
        )


def test_generate_hf_manifest() -> None:
    """Test generate_hf_manifest() creates manifest with download URLs."""
    # Test with a known model that has release assets
    model_id = "quicksrnetlarge"  # Known to have release-assets.yaml

    manifest = generate_hf_manifest(model_id, qaihm_version)

    # Should return a valid manifest
    assert manifest is not None, f"Expected manifest for {model_id}"
    assert manifest.assets, "Manifest should not be empty"
    assert manifest.aihm_version == qaihm_version

    # Download URLs only, never s3_keys
    for (_, chipset, runtime), asset_details in iter_assets(manifest):
        assert asset_details.download_url, (
            f"Asset {chipset}/{runtime.value} should have download_url"
        )
        assert not asset_details.HasField("s3_key")

    # Test edge case: model with no release assets
    # Find a model without release-assets.yaml
    model_without_assets = next(
        model_id
        for model_id in MODEL_IDS
        if not (QAIHM_MODELS_ROOT / model_id / "release-assets.yaml").exists()
    )

    manifest_none = generate_hf_manifest(model_without_assets, qaihm_version)
    assert manifest_none is None, (
        f"Model {model_without_assets} has no release assets, should return None"
    )
