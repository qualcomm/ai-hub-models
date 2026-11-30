# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

from pathlib import Path

import git  # noqa: TID251
import pytest

from qai_hub_models.utils import external_repo
from qai_hub_models.utils.external_repo import (
    SETUP_COMPLETE_MARKER,
    RepoConfig,
    clone_and_patch,
    compute_repo_hashes,
    get_cache_dir,
    setup_external_repos_impl,
)

REPO_NAME = "upstream"
PATCH_NAME = "upstream_patches.diff"
PATCH = """\
diff --git a/pkg/mod.py b/pkg/mod.py
--- a/pkg/mod.py
+++ b/pkg/mod.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
"""


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, RepoConfig]:
    upstream = tmp_path / "upstream_src"
    (upstream / "pkg").mkdir(parents=True)
    (upstream / "pkg" / "mod.py").write_text("VALUE = 1\n")
    repo = git.Repo.init(upstream)
    repo.index.add(["pkg/mod.py"])
    actor = git.Actor("test", "test@example.com")
    sha = repo.index.commit("init", author=actor, committer=actor).hexsha

    models_root = tmp_path / "models"
    ext = models_root / "fake_model" / "external_repos"
    ext.mkdir(parents=True)
    (ext / PATCH_NAME).write_text(PATCH)

    monkeypatch.setattr(external_repo, "QAIHM_MODELS_ROOT", models_root)
    monkeypatch.setattr(external_repo, "EXTERNAL_REPOS_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(external_repo, "IS_PIP_PACKAGE", False)
    monkeypatch.setattr(external_repo, "USE_SYMLINK_CACHE", True)
    monkeypatch.setattr(external_repo, "query_yes_no", lambda *a, **k: True)
    return ext, RepoConfig(upstream.as_uri(), sha, PATCH_NAME)


def _cached_repo(ext: Path, config: RepoConfig) -> Path:
    content_hash = compute_repo_hashes({REPO_NAME: config}, ext)[REPO_NAME]
    return get_cache_dir(ext, REPO_NAME, content_hash) / REPO_NAME


def test_fresh_clone_is_patched_and_marked(env: tuple[Path, RepoConfig]) -> None:
    ext, config = env
    paths = setup_external_repos_impl({REPO_NAME: config}, ext)

    assert (paths[REPO_NAME] / "pkg" / "mod.py").read_text().endswith("VALUE = 2\n")
    assert (_cached_repo(ext, config) / SETUP_COMPLETE_MARKER).exists()


def test_unpatched_cache_entry_is_recloned(env: tuple[Path, RepoConfig]) -> None:
    # A cache entry under the current hash that was never patched (e.g. copied
    # onto a runner from elsewhere) must not be trusted just because it exists.
    ext, config = env
    stale = _cached_repo(ext, config)
    (stale / "pkg").mkdir(parents=True)
    (stale / "pkg" / "mod.py").write_text("VALUE = 1\n")

    paths = setup_external_repos_impl({REPO_NAME: config}, ext)

    assert (paths[REPO_NAME] / "pkg" / "mod.py").read_text().endswith("VALUE = 2\n")


def test_complete_cache_entry_is_reused(
    env: tuple[Path, RepoConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    ext, config = env
    setup_external_repos_impl({REPO_NAME: config}, ext)
    (ext / f"{REPO_NAME}_hash.txt").unlink()
    (ext / REPO_NAME).unlink()

    def fail_clone(*args: object, **kwargs: object) -> None:
        raise AssertionError("complete cache entry should not be re-cloned")

    monkeypatch.setattr(external_repo, "_shallow_clone", fail_clone)
    paths = setup_external_repos_impl({REPO_NAME: config}, ext)

    assert (paths[REPO_NAME] / "pkg" / "mod.py").read_text().endswith("VALUE = 2\n")


def test_missing_patch_file_raises(
    env: tuple[Path, RepoConfig], tmp_path: Path
) -> None:
    ext, config = env
    with pytest.raises(FileNotFoundError):
        clone_and_patch(
            config.repo_url,
            config.commit_sha,
            tmp_path / "target",
            ext,
            REPO_NAME,
            ext / "does_not_exist.diff",
        )
