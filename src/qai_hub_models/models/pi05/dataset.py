# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from lerobot.configs.types import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.pi05 import make_pi05_pre_post_processors

from qai_hub_models.models.templates.corevision.image_processing import (
    resize_and_normalize,
)
from qai_hub_models.utils.base_dataset import (
    BaseDataset,
    DatasetMetadata,
    DatasetSplit,
)
from qai_hub_models.utils.input_spec import InputSpec

DATASET_REPO_ID = "HuggingFaceVLA/libero"

# The released compiled models were calibrated on at most this many frames (the
# quantize.py default and the cached data_n100.pt sets), chosen by this seed.
CALIBRATION_NUM_FRAMES = 100
CALIBRATION_SEED = 42


def calibration_frames(num_frames: int) -> list[int]:
    """
    The frames pi05 calibration can have used, covering both rules it has had.

    Since #3440 ``Pi05App.get_calibration_data`` takes ``sample_dataset``: a seed-42
    ``random_split`` over all frames. Before that it took frames ``0..N-1``. The
    released models do not record which, so both are listed.
    """
    first = list(range(min(CALIBRATION_NUM_FRAMES, num_frames)))
    if num_frames <= CALIBRATION_NUM_FRAMES:
        return first
    # The same draw as sample_dataset's random_split: the first N of a seeded permutation.
    generator = torch.Generator().manual_seed(CALIBRATION_SEED)
    sampled = torch.randperm(num_frames, generator=generator)[:CALIBRATION_NUM_FRAMES]
    return sorted(set(first) | set(sampled.tolist()))


def calibration_episodes(meta: LeRobotDatasetMetadata) -> set[int]:
    """The episodes holding any frame of :func:`calibration_frames`."""
    starts = np.array(
        [
            int(meta.episodes[e]["dataset_from_index"])
            for e in range(meta.total_episodes)
        ]
    )
    frames = np.array(calibration_frames(meta.total_frames))
    return {int(e) for e in np.searchsorted(starts, frames, side="right") - 1}


def eval_episodes(meta: LeRobotDatasetMetadata) -> list[int]:
    """Every episode calibration never touched, in order; set by the dataset alone."""
    used = calibration_episodes(meta)
    return [e for e in range(meta.total_episodes) if e not in used]


def eval_frame_indices(meta: LeRobotDatasetMetadata, tail_to_drop: int) -> np.ndarray:
    """
    Dataset-wide frame indices of the eval episodes, minus each episode's last frames.

    ``LeRobotDataset`` indexes frames dataset-wide and ignores its ``episodes`` argument
    when serving them, so the eval frames are selected here.
    """
    chunks = [
        np.arange(
            int(meta.episodes[e]["dataset_from_index"]),
            int(meta.episodes[e]["dataset_to_index"]) - tail_to_drop,
        )
        for e in eval_episodes(meta)
    ]
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)


def _to_raw_batch(raw_sample: dict[str, Any]) -> dict[str, Any]:
    """Turn one unbatched LeRobotDataset frame into a batch-of-1 raw batch."""
    raw_batch: dict[str, Any] = {}
    for k, v in raw_sample.items():
        if isinstance(v, torch.Tensor):
            raw_batch[k] = v.unsqueeze(0)
        elif isinstance(v, str):
            raw_batch[k] = [v]
        else:
            raw_batch[k] = v
    return raw_batch


class LiberoDataset(BaseDataset):
    """
    LIBERO dataset (via LeRobot) preprocessed for Pi05 calibration.

    Each sample is the official PI05 preprocessor output reduced to the
    model-ready tensors Pi05 components consume: resized/normalized camera
    images plus tokenized language. Downstream component inputs (backbone
    hidden states, action-expert KV caches) are built on the fly by
    Pi05App.get_calibration_data by running the upstream components.
    """

    def __init__(
        self,
        split: DatasetSplit = DatasetSplit.TRAIN,
        input_spec: InputSpec | None = None,
    ) -> None:
        # Function-scoped to break the import cycle: model.py imports
        # LiberoDataset at module level, so this module defers its model import
        # to here (runs once per instantiation, not a hot path).
        from qai_hub_models.models.pi05.model import (
            DEFAULT_CHECKPOINT,
            NUM_ACTION_STEPS,
            load_policy_config,
        )

        # Config-only load: the preprocessor needs no weights.
        cfg = load_policy_config(DEFAULT_CHECKPOINT)
        assert cfg.n_action_steps == NUM_ACTION_STEPS, (
            f"policy n_action_steps={cfg.n_action_steps} != NUM_ACTION_STEPS={NUM_ACTION_STEPS}"
        )
        self.num_action_steps = cfg.n_action_steps
        self.max_action_dim = cfg.max_action_dim
        self.action_dof = cfg.output_features["action"].shape[0]

        # Instantiating LeRobotDataset downloads/loads the data from the HF
        # cache; use its root as the dataset path so download_data() is a
        # no-op validated by the path existing.
        meta = LeRobotDatasetMetadata(DATASET_REPO_ID)
        self._lerobot = LeRobotDataset(
            DATASET_REPO_ID,
            delta_timestamps=self._delta_timestamps(meta.fps),
        )
        self._frames = self._select_frames(meta)
        BaseDataset.__init__(self, self._lerobot.root, split, input_spec)

        self.preprocessor, _ = make_pi05_pre_post_processors(
            config=cfg,
            dataset_stats=self._lerobot.meta.stats,
        )
        self.image_keys = sorted(
            k
            for k, v in cfg.input_features.items()
            if v.type == FeatureType.VISUAL and "empty" not in k
        )

    def _delta_timestamps(self, fps: float) -> dict[str, list[float]] | None:
        return None

    def _select_frames(self, meta: LeRobotDatasetMetadata) -> np.ndarray | None:
        """Dataset-wide frames served, in order; ``None`` serves every frame."""
        return None

    def _frame_of(self, index: int) -> int:
        return index if self._frames is None else int(self._frames[index])

    def _download_data(self) -> None:
        # Data is fetched by LeRobotDataset during __init__.
        pass

    def _validate_data(self) -> bool:
        # LeRobotDataset (loaded in __init__) is the source of truth; a non-empty
        # frame count means the HF cache is present and usable.
        return len(self) > 0

    def __getitem__(self, index: int) -> tuple[dict[str, torch.Tensor], int]:
        batch = self.preprocessor(_to_raw_batch(self._lerobot[self._frame_of(index)]))

        sample: dict[str, torch.Tensor] = {}
        for key in self.image_keys:
            img = batch[key]
            if img.ndim != 4:
                continue
            sample[key] = resize_and_normalize(img).squeeze(0)
        sample["observation.language.tokens"] = batch[
            "observation.language.tokens"
        ].squeeze(0)
        sample["observation.language.attention_mask"] = (
            batch["observation.language.attention_mask"].squeeze(0).to(torch.float32)
        )
        # Label is unused for calibration; return 0 (an int collates cleanly and
        # keeps the (dict, int) sample type simple), matching other datasets.
        return sample, 0

    def __len__(self) -> int:
        return self._lerobot.num_frames if self._frames is None else len(self._frames)

    @staticmethod
    def default_samples_per_job() -> int:
        return 100

    @staticmethod
    def get_dataset_metadata() -> DatasetMetadata:
        return DatasetMetadata(
            link="https://huggingface.co/datasets/HuggingFaceVLA/libero",
            split_description="LIBERO training split (via LeRobot)",
        )


class LiberoEvalDataset(LiberoDataset):
    """
    LIBERO frames paired with their ground-truth action chunk.

    Each sample is ``((*camera_images, lang_tokens, lang_mask, noise), gt)``.
    The camera images are the preprocessor's ``[0, 1]`` images at the dataset's
    resolution: ``Pi05App`` resizes and normalizes them, so doing it here too would
    normalize twice. ``gt`` is the preprocessor-normalized
    ``[NUM_ACTION_STEPS, action_dof]`` chunk starting at the frame. Noise is seeded by
    the dataset frame so FP and on-device runs denoise from the same starting point.

    Frames come only from episodes calibration never touched (see
    :func:`eval_episodes`), minus the last ``NUM_ACTION_STEPS - 1`` of each so no
    ground-truth step is padding.
    """

    def _delta_timestamps(self, fps: float) -> dict[str, list[float]]:
        return {"action": [i / fps for i in range(self.num_action_steps)]}

    def _select_frames(self, meta: LeRobotDatasetMetadata) -> np.ndarray:
        return eval_frame_indices(meta, self.num_action_steps - 1)

    def __getitem__(  # type: ignore[override]
        self, index: int
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        frame = self._frame_of(index)
        batch = self.preprocessor(_to_raw_batch(self._lerobot[frame]))

        images = tuple(batch[key].squeeze(0) for key in self.image_keys)
        tokens = batch["observation.language.tokens"].squeeze(0)
        mask = batch["observation.language.attention_mask"].squeeze(0)
        noise = torch.normal(
            0.0,
            1.0,
            size=(self.num_action_steps, self.max_action_dim),
            generator=torch.Generator().manual_seed(frame),
        )
        gt = batch["action"].squeeze(0)[:, : self.action_dof]
        return (*images, tokens, mask.to(torch.float32), noise), gt

    @staticmethod
    def get_dataset_metadata() -> DatasetMetadata:
        return DatasetMetadata(
            link="https://huggingface.co/datasets/HuggingFaceVLA/libero",
            split_description=(
                "LIBERO episodes never used for calibration, with full 50-step "
                "ground-truth action chunks (via LeRobot)"
            ),
        )
