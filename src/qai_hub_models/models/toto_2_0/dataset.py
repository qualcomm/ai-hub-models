# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import torch
from qai_hub_models_cli.common import LOCAL_STORE_DEFAULT_PATH

from qai_hub_models.models.toto_2_0.model_patches import causal_standardize
from qai_hub_models.utils.asset_loaders import CachedWebDatasetAsset
from qai_hub_models.utils.base_dataset import BaseDataset, DatasetMetadata, DatasetSplit

_LOGGER = logging.getLogger(__name__)
# Mirror of https://huggingface.co/datasets/Datadog/BOOM (Apache-2.0).
BOOM_DATASET_ID = "boom"
BOOM_ASSET_VERSION = 1
PATCH_SIZE = 32
# Configs whose series are long enough for a 512-step context plus 32-step future.
BOOM_CONFIGS = ("ds-0-T", "ds-102-T", "ds-9-5T", "ds-12-10S", "ds-13-10S")
CONTEXT_LENGTH = 512
PREDICTION_LENGTH = 32
WINDOWS_PER_SERIES = 4
# Size of the VAL split, which evaluation loads; evaluation submits it as a single inference job.
VAL_WINDOW_COUNT = 224
CANDIDATE_STARTS = 64
# Contexts whose spread is below this fraction of their peak magnitude collapse to zero after scaling.
RELATIVE_STD_FLOOR = 1e-3
# Chronological cuts: TRAIN (calibration) is [0, 50%), VAL [50%, 75%), TEST [75%, 100%).
TRAIN_FRACTION = 0.5
VAL_END_FRACTION = 0.75
# Mirrors gluonts.time_feature.seasonality.DEFAULT_SEASONALITIES.
BASE_SEASONALITIES = {
    "S": 3600,
    "T": 1440,
    "H": 24,
    "D": 1,
    "W": 1,
    "M": 12,
    "B": 5,
    "Q": 4,
}
DEFAULT_BOOM_PATH = Path(LOCAL_STORE_DEFAULT_PATH) / "datasets" / "boom"


def shard_filename(config: str) -> str:
    return f"{config}/data-00000-of-00001.arrow"


def shard_asset(config: str) -> CachedWebDatasetAsset:
    return CachedWebDatasetAsset.from_asset_store(
        BOOM_DATASET_ID, BOOM_ASSET_VERSION, shard_filename(config)
    )


def seasonality_for_freq(freq: str) -> int:
    """Seasonal period for a pandas-style frequency such as "T" or "5T"."""
    match = re.fullmatch(r"(\d*)([A-Za-z]+)", freq)
    if match is None:
        return 1
    multiple = int(match.group(1) or 1)
    base = BASE_SEASONALITIES.get(match.group(2), 1)
    return base // multiple if base % multiple == 0 else 1


def seasonal_naive_scale(history: np.ndarray, seasonality: int) -> float:
    """Mean absolute seasonal-naive error over the observed history (MASE denominator)."""
    lag = seasonality if 1 <= seasonality < history.size else 1
    return float(np.mean(np.abs(history[lag:] - history[:-lag])))


def is_informative(context: np.ndarray) -> bool:
    return bool(context.std() > RELATIVE_STD_FLOOR * np.abs(context).max())


def split_bounds(length: int, split: DatasetSplit) -> tuple[int, int]:
    """Chronological ``[start, end)`` region of a series that belongs to ``split``."""
    train_end = int(length * TRAIN_FRACTION)
    val_end = int(length * VAL_END_FRACTION)
    return {
        DatasetSplit.TRAIN: (0, train_end),
        DatasetSplit.VAL: (train_end, val_end),
        DatasetSplit.TEST: (val_end, length),
    }[split]


def select_windows(
    series: np.ndarray,
    freq: str,
    split: DatasetSplit,
    rejected: Counter[str] | None = None,
) -> list[tuple[int, float]]:
    """Valid ``(start, mase_scale)`` windows inside ``split``.

    Evaluation splits keep every stride-``PREDICTION_LENGTH`` window. TRAIN is
    subsampled to ``WINDOWS_PER_SERIES`` evenly spaced windows for calibration.
    Windows that fail validation are counted by reason in ``rejected``.
    """
    window_length = CONTEXT_LENGTH + PREDICTION_LENGTH
    region_start, region_end = split_bounds(series.size, split)
    low, high = region_start, region_end - window_length
    if high < low:
        return []
    if split == DatasetSplit.TRAIN:
        starts = np.linspace(
            low, high, num=min(CANDIDATE_STARTS, high - low + 1), dtype=np.int64
        ).tolist()
    else:
        starts = range(low, high + 1, PREDICTION_LENGTH)
    seasonality = seasonality_for_freq(freq)
    candidates: list[tuple[int, float]] = []
    for start in starts:
        context = series[start : start + CONTEXT_LENGTH]
        future = series[start + CONTEXT_LENGTH : start + window_length]
        if not (np.isfinite(context).all() and np.isfinite(future).all()):
            reason = "non_finite"
        elif not is_informative(context):
            reason = "uninformative"
        else:
            scale = seasonal_naive_scale(context, seasonality)
            if scale > 0:
                candidates.append((int(start), scale))
                continue
            reason = "zero_scale"
        if rejected is not None:
            rejected[reason] += 1
    if split != DatasetSplit.TRAIN or len(candidates) <= WINDOWS_PER_SERIES:
        return candidates
    picks = np.linspace(0, len(candidates) - 1, num=WINDOWS_PER_SERIES).round()
    return [candidates[int(index)] for index in picks]


def iter_series(shard: Path) -> Iterator[tuple[np.ndarray, str]]:
    with pa.ipc.open_stream(shard) as reader:
        for batch in reader:
            targets = batch.column("target")
            for index, freq in enumerate(batch.column("freq").to_pylist()):
                series = targets[index].values.to_numpy(zero_copy_only=False)
                yield np.asarray(series, dtype=np.float64), freq


class BoomDataset(BaseDataset):
    """BOOM univariate windows: 512-step context, 32-step future, and MASE scale.

    Shards are read in place from the AI Hub asset store. Windows are fully observed:
    no NaN in the context or the future.
    Items are ``(target, (future, mase_scale, loc, scale))`` with shapes ``target`` ``(1, 512)``,
    ``future`` ``(1, 32)``, ``mase_scale`` ``(1,)``, and ``loc``/``scale`` ``(1, 512)``.
    ``target`` is the causally standardized context, which is the deployed graph input;
    ``loc`` and ``scale`` map the graph output back to data space on the host.
    """

    def __init__(
        self,
        dataset_path: str | Path | None = None,
        split: DatasetSplit = DatasetSplit.VAL,
        input_spec: Any = None,
    ) -> None:
        super().__init__(dataset_path or DEFAULT_BOOM_PATH, split, input_spec)
        self.rejected_windows: Counter[str] = Counter()
        self._load_windows()

    def _download_data(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        for config in BOOM_CONFIGS:
            shard_asset(config).fetch()

    def _validate_data(self) -> bool:
        return all(shard_asset(config).is_fetched for config in BOOM_CONFIGS)

    def _iter_windows(self) -> Iterator[tuple[np.ndarray, int, float]]:
        for config in BOOM_CONFIGS:
            for values, freq in iter_series(shard_asset(config).path):
                for start, scale in select_windows(
                    values, freq, self.split, self.rejected_windows
                ):
                    yield values, start, scale

    def _load_windows(self) -> None:
        contexts: list[np.ndarray] = []
        futures: list[np.ndarray] = []
        scales: list[float] = []
        for values, start, scale in self._iter_windows():
            context_end = start + CONTEXT_LENGTH
            contexts.append(values[start:context_end].astype(np.float32))
            futures.append(
                values[context_end : context_end + PREDICTION_LENGTH].astype(np.float32)
            )
            scales.append(scale)
        if not scales:
            raise ValueError(f"No BOOM windows for split {self.split_str}")
        if self.rejected_windows:
            _LOGGER.info(
                "BOOM %s split rejected windows by reason: %s",
                self.split_str,
                dict(self.rejected_windows),
            )
        self._contexts = np.stack(contexts)[:, np.newaxis]
        self._future = np.stack(futures)
        self._mase_scale = np.asarray(scales, dtype=np.float32)

    def __len__(self) -> int:
        return int(self._mase_scale.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """
        Return one window as causally standardized context and ground truth.

        Parameters
        ----------
        index
            Window index into this split.

        Returns
        -------
        standardized : torch.Tensor
            Shape (1, 512), float32, causally standardized per patch from past values only.
        gt : tuple[torch.Tensor, ...]
            ``(future, mase_scale, loc, scale)``: future (1, 32) raw values, mase_scale (1,),
            loc and scale (1, 512) used to standardize the context.
        """
        context = torch.from_numpy(self._contexts[index])
        standardized, loc, scale = causal_standardize(context, PATCH_SIZE)
        future = torch.from_numpy(self._future[index]).unsqueeze(0)
        mase_scale = torch.tensor([self._mase_scale[index]], dtype=torch.float32)
        return standardized, (future, mase_scale, loc, scale)

    @staticmethod
    def default_samples_per_job() -> int:
        return VAL_WINDOW_COUNT

    @staticmethod
    def default_num_calibration_samples() -> int:
        return 16

    @staticmethod
    def get_dataset_metadata() -> DatasetMetadata:
        return DatasetMetadata(
            link="https://huggingface.co/datasets/Datadog/BOOM",
            split_description="BOOM univariate series, chronological: TRAIN [0%, 50%) for calibration, VAL [50%, 75%), TEST [75%, 100%). Subset of 512-step context and 32-step horizon, not the full leaderboard. MASE scale is the seasonal-naive error over the 512-step context only, so MASE is not comparable to leaderboard numbers that use the full history.",
        )
