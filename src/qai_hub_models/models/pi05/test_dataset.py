# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

pytest.importorskip(
    "lerobot",
    reason="This test requires lerobot (pi05's requirements).",
)

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.utils.constants import HF_LEROBOT_HOME
from torch.utils.data import Subset, TensorDataset

from qai_hub_models.models.pi05 import model as pi05_model
from qai_hub_models.models.pi05.app import Pi05App
from qai_hub_models.models.pi05.dataset import (
    CALIBRATION_NUM_FRAMES,
    DATASET_REPO_ID,
    LiberoDataset,
    LiberoEvalDataset,
    calibration_episodes,
    calibration_frames,
    eval_episodes,
    eval_frame_indices,
)
from qai_hub_models.utils.base_dataset import DatasetSplit
from qai_hub_models.utils.evaluate.helpers import sample_dataset

NUM_EPISODES = 40
EPISODE_LENGTH = 60
CHUNK = 50


def _meta(
    num_episodes: int = NUM_EPISODES, length: int = EPISODE_LENGTH
) -> LeRobotDatasetMetadata:
    episodes = {
        e: {"dataset_from_index": e * length, "dataset_to_index": (e + 1) * length}
        for e in range(num_episodes)
    }
    return SimpleNamespace(
        episodes=episodes,
        total_episodes=num_episodes,
        total_frames=num_episodes * length,
        fps=10.0,
    )


def _episode_of(meta: Any, frame: int) -> int:
    return next(
        e
        for e in range(meta.total_episodes)
        if meta.episodes[e]["dataset_from_index"]
        <= frame
        < meta.episodes[e]["dataset_to_index"]
    )


def test_calibration_frames_cover_both_sampling_rules() -> None:
    num_frames = 273465
    frames = set(calibration_frames(num_frames))
    # Pre-#3440 rule: the first N frames.
    assert set(range(CALIBRATION_NUM_FRAMES)) <= frames
    # Current rule: what Pi05App.get_calibration_data's sample_dataset draws.
    sampled = sample_dataset(
        TensorDataset(torch.arange(num_frames)), CALIBRATION_NUM_FRAMES
    )
    assert isinstance(sampled, Subset)
    assert len(sampled.indices) == CALIBRATION_NUM_FRAMES
    assert set(sampled.indices) <= frames
    assert frames == set(range(CALIBRATION_NUM_FRAMES)) | set(sampled.indices)


def test_calibration_frames_are_deterministic() -> None:
    assert calibration_frames(10_000) == calibration_frames(10_000)


def test_calibration_frames_of_a_tiny_dataset_are_all_frames() -> None:
    assert calibration_frames(7) == list(range(7))


def test_calibration_and_eval_episodes_are_disjoint_on_synthetic_metadata() -> None:
    meta = _meta()
    used = calibration_episodes(meta)
    held = set(eval_episodes(meta))
    assert used
    assert held
    assert used.isdisjoint(held)
    assert used | held == set(range(NUM_EPISODES))


def test_calibration_episodes_hold_every_calibration_frame() -> None:
    meta = _meta()
    used = calibration_episodes(meta)
    for frame in calibration_frames(meta.total_frames):
        assert _episode_of(meta, frame) in used


def test_eval_frames_never_fall_in_a_calibration_episode() -> None:
    meta = _meta()
    used = calibration_episodes(meta)
    frames = eval_frame_indices(meta, CHUNK - 1)
    assert len(frames) > 0
    assert {_episode_of(meta, int(f)) for f in frames}.isdisjoint(used)
    assert set(frames.tolist()).isdisjoint(calibration_frames(meta.total_frames))


def test_eval_frames_do_not_depend_on_num_samples() -> None:
    meta = _meta()
    assert np.array_equal(
        eval_frame_indices(meta, CHUNK - 1), eval_frame_indices(meta, CHUNK - 1)
    )
    assert eval_episodes(meta) == eval_episodes(meta)


def test_frames_near_an_episode_end_are_dropped() -> None:
    meta = _meta()
    frames = eval_frame_indices(meta, CHUNK - 1)
    for episode in eval_episodes(meta):
        in_episode = frames[
            (frames >= episode * EPISODE_LENGTH)
            & (frames < (episode + 1) * EPISODE_LENGTH)
        ]
        # Every kept frame has a full 50-step chunk before its episode ends.
        assert in_episode.min() == episode * EPISODE_LENGTH
        assert in_episode.max() + CHUNK <= (episode + 1) * EPISODE_LENGTH
        assert len(in_episode) == EPISODE_LENGTH - CHUNK + 1


def test_a_short_episode_contributes_no_eval_frame() -> None:
    meta = _meta(length=CHUNK - 10)
    assert len(eval_frame_indices(meta, CHUNK - 1)) == 0


def test_calibration_and_eval_episodes_are_disjoint_on_the_real_dataset() -> None:
    if not (HF_LEROBOT_HOME / DATASET_REPO_ID / "meta").exists():
        pytest.skip("LIBERO metadata is not in the local LeRobot cache")
    meta = LeRobotDatasetMetadata(DATASET_REPO_ID)
    used = calibration_episodes(meta)
    held = eval_episodes(meta)
    assert used
    assert held
    assert used.isdisjoint(held)
    assert used | set(held) == set(range(meta.total_episodes))
    # Every frame calibration could have used is in a non-eval episode.
    starts = np.array(
        [
            int(meta.episodes[e]["dataset_from_index"])
            for e in range(meta.total_episodes)
        ]
    )
    episodes_of_frames = (
        np.searchsorted(starts, calibration_frames(meta.total_frames), side="right") - 1
    )
    assert set(episodes_of_frames.tolist()) == used
    eval_frames = eval_frame_indices(meta, CHUNK - 1)
    assert set(
        (np.searchsorted(starts, eval_frames, side="right") - 1).tolist()
    ).isdisjoint(used)


def test_calibration_dataset_serves_every_frame_as_before() -> None:
    ds = object.__new__(LiberoDataset)
    ds._frames = None
    ds._lerobot = Mock(num_frames=273465)
    assert len(ds) == 273465
    assert ds._frame_of(12345) == 12345


def test_eval_dataset_metadata_says_calibration_episodes_are_excluded() -> None:
    assert "never used for calibration" in (
        LiberoEvalDataset.get_dataset_metadata().split_description
    )
    assert "training split" in LiberoDataset.get_dataset_metadata().split_description
    assert DatasetSplit.TRAIN != DatasetSplit.VAL


def _eval_dataset_with(frame: dict[str, Any]) -> LiberoEvalDataset:
    """An eval dataset whose LeRobot frame and preprocessor are fakes."""
    ds = object.__new__(LiberoEvalDataset)
    ds.num_action_steps = CHUNK
    ds.max_action_dim = 32
    ds.action_dof = 7
    ds.image_keys = ["observation.images.image", "observation.images.image2"]
    ds._frames = np.array([5])
    ds._lerobot = Mock()
    ds._lerobot.__getitem__ = Mock(return_value=frame)
    ds.preprocessor = lambda batch: {
        **batch,
        "observation.language.tokens": torch.zeros(1, 8, dtype=torch.long),
        "observation.language.attention_mask": torch.ones(1, 8),
        "action": torch.zeros(1, CHUNK, 32),
    }
    return ds


def _raw_frame() -> dict[str, Any]:
    gen = torch.Generator().manual_seed(0)
    return {
        "observation.images.image": torch.rand(3, 256, 256, generator=gen),
        "observation.images.image2": torch.rand(3, 256, 256, generator=gen),
    }


def test_eval_dataset_returns_raw_unit_range_images() -> None:
    # Before the fix the dataset returned 224x224 images already in [-1, 1].
    (img1, img2, *_), _ = _eval_dataset_with(_raw_frame())[0]
    for img in (img1, img2):
        assert img.shape == (3, 256, 256)
        assert img.min() >= 0.0
        assert img.max() <= 1.0


def test_an_eval_image_reaches_the_vision_encoder_normalized_exactly_once() -> None:
    (img, *_), _ = _eval_dataset_with(_raw_frame())[0]
    app = object.__new__(Pi05App)
    seen = app._resize_and_normalize_image(img.unsqueeze(0))
    # Once: [0, 1] -> [-1, 1], padding at -1. Twice would put the padding at -3.
    assert seen.shape == (1, 3, 224, 224)
    assert seen.min() >= -1.0 - 1e-6
    assert seen.max() <= 1.0 + 1e-6


def test_eval_noise_is_seeded_by_the_dataset_frame_not_the_split_position() -> None:
    ds = _eval_dataset_with(_raw_frame())
    first = ds[0][0][-1]
    again = ds[0][0][-1]
    assert torch.equal(first, again)
    expected = torch.normal(
        0.0, 1.0, size=(CHUNK, 32), generator=torch.Generator().manual_seed(5)
    )
    assert torch.equal(first, expected)


def test_eval_dataset_selects_frames_from_eval_episodes_with_the_chunk_tail_dropped() -> (
    None
):
    ds = object.__new__(LiberoEvalDataset)
    ds.num_action_steps = CHUNK
    meta = _meta()
    assert np.array_equal(ds._select_frames(meta), eval_frame_indices(meta, CHUNK - 1))
    assert object.__new__(LiberoDataset)._select_frames(meta) is None


def test_policy_chunk_length_must_match_the_model_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Mock(n_action_steps=pi05_model.NUM_ACTION_STEPS + 1)
    monkeypatch.setattr(pi05_model, "load_policy_config", lambda *_: cfg)
    with pytest.raises(AssertionError, match="n_action_steps"):
        LiberoDataset()
