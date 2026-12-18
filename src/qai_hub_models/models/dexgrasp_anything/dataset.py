# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import hashlib
import json
import pickle
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from qai_hub_models.models.dexgrasp_anything.constants import (
    D_X,
    NUM_COND_POINTS,
    NUM_TRANSLATION_DIMS,
    POS_DIMS,
)
from qai_hub_models.utils.asset_loaders import CachedWebDatasetAsset
from qai_hub_models.utils.base_dataset import BaseDataset, DatasetMetadata, DatasetSplit
from qai_hub_models.utils.file_hash import hash_file
from qai_hub_models.utils.input_spec import InputSpec

# Preprocessed re-release from DexGrasp-Anything's own dataset page (same HF
# namespace already trusted for the model weights). License: BSD-2-Clause per
# the HF dataset card. Original data: https://github.com/4DVLab/RealDex.
# Pinned to a commit (rather than `main`) plus a SHA256 check in
# _download_data(), since this archive is unpickled on load.
REALDEX_REVISION = "b9277b4ea0051a9f969c6fc7fac6f44cf57185b2"
REALDEX_URL = f"https://huggingface.co/datasets/GaussionZhong/DexGrasp-Anything/resolve/{REALDEX_REVISION}/Realdex.zip"
REALDEX_SHA256 = "00afd7f00e73e88fe3f4d0a16acef56a8d9d587e3fe606e9f863771631e2cb8a"
REALDEX_FOLDER_NAME = "realdex"
REALDEX_VERSION = 1
REALDEX_ASSET = CachedWebDatasetAsset(
    REALDEX_URL, REALDEX_FOLDER_NAME, REALDEX_VERSION, "Realdex.zip"
)

# ShadowHand joint-angle limits and RealDex's observed global-translation
# range. qpos is normalized to [-1, 1] over this range to match the space
# DexGrasp-Anything's denoiser was trained to predict noise over -- copied
# from upstream DexGrasp-Anything's `datasets/real_dex.py` at the pinned
# commit: https://github.com/4DVLab/DexGrasp-Anything/blob/86353d710ca71d0f547f0d8b15cc8ca959c78163/datasets/real_dex.py
# denormalize_qpos() below maps a generated sample back to metres and radians.
JOINT_ANGLE_LOWER = torch.tensor(
    [
        -0.5235988,
        -0.7853982,
        -0.43633232,
        0.0,
        0.0,
        0.0,
        -0.43633232,
        0.0,
        0.0,
        0.0,
        -0.43633232,
        0.0,
        0.0,
        0.0,
        0.0,
        -0.43633232,
        0.0,
        0.0,
        0.0,
        -1.047,
        0.0,
        -0.2618,
        -0.5237,
        0.0,
    ]
)
JOINT_ANGLE_UPPER = torch.tensor(
    [
        0.17453292,
        0.61086524,
        0.43633232,
        1.5707964,
        1.5707964,
        1.5707964,
        0.43633232,
        1.5707964,
        1.5707964,
        1.5707964,
        0.43633232,
        1.5707964,
        1.5707964,
        1.5707964,
        0.6981317,
        0.43633232,
        1.5707964,
        1.5707964,
        1.5707964,
        1.047,
        1.309,
        0.2618,
        0.5237,
        1.0,
    ]
)
GLOBAL_TRANS_LOWER = torch.tensor([-0.13128923, -0.10665303, -0.45753425])
GLOBAL_TRANS_UPPER = torch.tensor([0.12772022, 0.22954416, -0.21764427])


def normalize(
    value: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor
) -> torch.Tensor:
    return torch.div(value - lower, upper - lower) * 2.0 - 1.0


def canonicalize_translation(
    trans_raw: torch.Tensor, rot_mat: torch.Tensor, scale: float
) -> torch.Tensor:
    """
    Undoes a trial's own rotation/scale placement of the object, mapping a
    raw translation into the object's own frame, then normalizes it to
    [-1, 1]. Shared by `RealDexDataset` (building `object_qpos_catalog`) and
    the grasp evaluator (canonicalizing a predicted translation the same
    way), so the two stay in the same frame.
    """
    canonical_trans_raw = scale * (rot_mat.to(trans_raw.dtype).T @ trans_raw)
    return normalize(canonical_trans_raw, GLOBAL_TRANS_LOWER, GLOBAL_TRANS_UPPER)


def _denormalize(
    value: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor
) -> torch.Tensor:
    return (value + 1.0) / 2.0 * (upper - lower) + lower


def denormalize_qpos(qpos: torch.Tensor) -> torch.Tensor:
    """
    Maps a grasp qpos from the normalized [-1, 1] space the model was trained
    on back to metres (translation) and radians (ShadowHand joint angles).

    Does not apply DexGrasp-Anything's upstream physics-guided refinement
    (e.g. penetration/contact cleanup) -- this repo does not ship that
    post-processing step, so a denormalized qpos may not be collision-free.

    Parameters
    ----------
    qpos
        Grasp pose parameters, shape (..., 27), float32, normalized to
        [-1, 1] (3 translation + 24 ShadowHand joint angles).

    Returns
    -------
    qpos_physical : torch.Tensor
        Same shape as `qpos`. The first `NUM_TRANSLATION_DIMS` columns are
        translation in metres, the remaining `NUM_JOINT_DIMS` are ShadowHand
        joint angles in radians.
    """
    trans = _denormalize(
        qpos[..., :NUM_TRANSLATION_DIMS], GLOBAL_TRANS_LOWER, GLOBAL_TRANS_UPPER
    )
    joints = _denormalize(
        qpos[..., NUM_TRANSLATION_DIMS:D_X], JOINT_ANGLE_LOWER, JOINT_ANGLE_UPPER
    )
    return torch.cat([trans, joints], dim=-1)


def normalize_qpos(trans: torch.Tensor, joints: torch.Tensor) -> torch.Tensor:
    """Inverse of `denormalize_qpos()`: maps raw translation (metres) and ShadowHand joint angles (radians) to qpos normalized to [-1, 1]."""
    return torch.cat(
        [
            normalize(trans, GLOBAL_TRANS_LOWER, GLOBAL_TRANS_UPPER),
            normalize(joints, JOINT_ANGLE_LOWER, JOINT_ANGLE_UPPER),
        ],
        dim=-1,
    )


def split_pos_feat(pos_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Splits a stacked point-cloud tensor into `pos` (xyz) and `feat` (surface
    normals) along DexGrasp-Anything's fixed 6-column layout: the first
    `POS_DIMS` columns are `pos`, the remaining `POS_DIMS` are `feat`.
    """
    return pos_feat[..., :POS_DIMS].contiguous(), pos_feat[..., POS_DIMS:].contiguous()


def _verify_sha256(path: Path, expected: str) -> None:
    actual = hash_file(path, hashlib.sha256()).hexdigest()
    if actual != expected:
        raise ValueError(
            f"SHA256 mismatch for {path}: expected {expected}, got {actual}"
        )


class RealDexDataset(BaseDataset):
    """
    RealDex: object point clouds paired with ShadowHand grasp poses captured
    on real hardware (https://github.com/4DVLab/RealDex).

    Each item pairs one object's point cloud with one recorded grasp for
    that object, matching DexGrasp-Anything's own input/output contract: see
    `split_pos_feat()` for the `pos_feat` column layout consumed by
    `encode_scene_cond()` (`app.py`); the label is the 27-dim grasp qpos (3
    translation + 24 ShadowHand joint angles), normalized to [-1, 1] to match
    the space the denoiser was trained on. `object_qpos_catalog` holds every
    recorded grasp per object, with translations canonicalized into the
    object's own frame; see `GraspPoseMeanAbsoluteErrorEvaluator` for why
    evaluation matches against those instead of a single paired index.
    """

    def __init__(
        self,
        split: DatasetSplit = DatasetSplit.VAL,
        input_spec: InputSpec | None = None,
        catalog_only: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        split
            Train or validation split.
        input_spec
            Unused; the dataset has a fixed input shape.
        catalog_only
            Skip loading point clouds and building per-item frames -- only
            `object_qpos_catalog`/`object_names` are populated; point clouds
            are the expensive part of construction. See
            `load_qpos_catalog_and_names`. A dataset built this way has
            length 0 and can't be indexed.
        """
        self.realdex_path = REALDEX_ASSET.extracted_path / "Realdex"
        self.catalog_only = catalog_only
        self.frames: list[dict] = []
        self.scene_pcds: dict[str, np.ndarray] = {}
        self.object_qpos_catalog: dict[str, torch.Tensor] = {}
        # Ids for __getitem__'s object_id (see there for why this can't be a
        # str): index into this list to recover the object name. Assigned
        # from the train+test union (not just this instance's split) so the
        # ids line up with any other RealDexDataset instance, e.g. the one
        # the evaluator builds separately for object_qpos_catalog.
        self.object_names: list[str] = []
        super().__init__(self.realdex_path, split, input_spec)
        self._load_frames()

    def _grasp_json_path(self) -> Path:
        return self.realdex_path / "grasp.json"

    def _grasp_pt_path(self) -> Path:
        return self.realdex_path / "realdex_shadowhand_downsample.pt"

    def _scene_pcd_path(self) -> Path:
        return self.realdex_path / "object_pcds_nors.npz"

    def _validate_data(self) -> bool:
        if not (
            self._grasp_json_path().exists()
            and self._grasp_pt_path().exists()
            and self._scene_pcd_path().exists()
        ):
            return False
        try:
            with np.load(self._scene_pcd_path(), allow_pickle=False) as npz:
                _ = npz.files
        except Exception:
            # A run interrupted mid-conversion can leave a truncated npz
            # that exists but won't open -- treat that as missing data.
            return False
        return True

    def _download_data(self) -> None:
        if REALDEX_ASSET.is_extracted:
            # download_data() already deleted the corrupted Realdex/
            # subfolder, but not its parent extracted_path, so the asset
            # still thinks it's extracted -- force a clean re-fetch/extract.
            shutil.rmtree(REALDEX_ASSET.extracted_path)
        zip_path = REALDEX_ASSET.fetch(extract=False)
        _verify_sha256(Path(zip_path), REALDEX_SHA256)
        REALDEX_ASSET.extract()
        self._convert_scene_pcds_to_npz()

    def _convert_scene_pcds_to_npz(self) -> None:
        # The upstream archive only ships this as a pickle; convert it once,
        # right after the SHA256 check above, to a format that doesn't need
        # unpickling on every subsequent load. Written to a temp path and
        # renamed into place, so a run interrupted mid-write can't leave a
        # truncated file at the final path.
        pkl_path = self.realdex_path / "object_pcds_nors.pkl"
        with open(pkl_path, "rb") as f:
            scene_pcds = pickle.load(f)
        final_path = self._scene_pcd_path()
        tmp_path = final_path.with_name(final_path.name + ".tmp")
        with open(tmp_path, "wb") as f:
            np.savez(f, **scene_pcds)
        tmp_path.rename(final_path)
        pkl_path.unlink()

    def _load_frames(self) -> None:
        with open(self._grasp_json_path()) as f:
            splits = json.load(f)
        object_names = set(
            splits["_train_split"]
            if self.split == DatasetSplit.TRAIN
            else splits["_test_split"]
        )
        self.object_names = sorted(
            set(splits["_train_split"]) | set(splits["_test_split"])
        )
        object_name_to_id = {name: i for i, name in enumerate(self.object_names)}

        grasp_data = torch.load(
            self._grasp_pt_path(), map_location="cpu", weights_only=True
        )
        if not self.catalog_only:
            with np.load(self._scene_pcd_path(), allow_pickle=False) as npz:
                self.scene_pcds = {k: npz[k] for k in npz.files}

        qposes_by_object: dict[str, list[torch.Tensor]] = {}
        for mdata in grasp_data["metadata"]:
            if mdata["object_name"] not in object_names:
                continue
            rot_mat = mdata["rotations"].numpy().T
            scale = mdata["scale"]
            qpos = normalize_qpos(mdata["translations"], mdata["joint_positions"])
            joints = qpos[NUM_TRANSLATION_DIMS:]
            if not self.catalog_only:
                self.frames.append(
                    {
                        "object_name": mdata["object_name"],
                        "object_id": object_name_to_id[mdata["object_name"]],
                        "object_rot_mat": rot_mat,
                        "scale": scale,
                        "qpos": qpos,
                    }
                )
            # Each trial records translation in that trial's own rotated,
            # scaled placement of the object, so raw translations aren't
            # comparable across trials. Undo the placement (the same
            # rotation/scale `__getitem__` applies to that trial's point
            # cloud) to get a translation relative to the object itself,
            # comparable across every trial of this object.
            canonical_trans = canonicalize_translation(
                mdata["translations"], torch.from_numpy(rot_mat), scale
            )
            canonical_qpos = torch.cat([canonical_trans, joints], dim=0)
            qposes_by_object.setdefault(mdata["object_name"], []).append(canonical_qpos)

        self.object_qpos_catalog = {
            name: torch.stack(qposes) for name, qposes in qposes_by_object.items()
        }

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, int, torch.Tensor, float]]:
        """
        Parameters
        ----------
        index
            Index of the grasp sample to retrieve.

        Returns
        -------
        pos_feat : torch.Tensor
            Point cloud, shape (NUM_COND_POINTS, 6), float32. Columns 0:3
            are xyz position, columns 3:6 are surface normals.
        label : tuple[torch.Tensor, int, torch.Tensor, float]
            qpos
                One recorded grasp pose for this object, shape (27,),
                float32, normalized to [-1, 1] (3 translation + 24
                ShadowHand joint angles).
            object_id
                Index into `object_names` for the object this grasp was
                recorded for -- a plain int, not a str (which would break
                the cached on-device eval path requiring every gt field to
                be a tensor); see `GraspPoseMeanAbsoluteErrorEvaluator` for
                how it's used to look up `object_qpos_catalog`.
            object_rot_mat
                The rotation this item's point cloud was placed with, shape
                (3, 3), float32.
            scale
                The scale this item's point cloud was placed with. Plain
                int/float here; both are batched into tensors by the eval
                DataLoader's default collation.
        """
        frame = self.frames[index]
        scene_pc = self.scene_pcds[frame["object_name"]] * (1.0 / frame["scale"])
        rot_mat = frame["object_rot_mat"]

        if len(scene_pc) < NUM_COND_POINTS:
            raise ValueError(
                f"Object {frame['object_name']!r} has only {len(scene_pc)} points, "
                f"fewer than the {NUM_COND_POINTS} the exported model requires."
            )

        # Seeded by object id (stable across frame order/split, unlike dataset
        # index) so every grasp recorded for the same object resamples the
        # same point subset -- avoids adding subset variance to the MAE
        # across an object's grasps; a deviation from upstream's eval inputs,
        # see the _GRASP_QPOS_MAE description in evaluator.py. Resampled
        # before rotating, so the einsums below only transform the kept
        # points instead of the whole cloud.
        rng = np.random.RandomState(frame["object_id"])
        resample_idx = rng.permutation(len(scene_pc))[:NUM_COND_POINTS]
        subset = scene_pc[resample_idx]
        xyz = np.einsum("mn,kn->km", rot_mat, subset[:, :POS_DIMS])
        normals = np.einsum("mn,kn->km", rot_mat, subset[:, POS_DIMS:])
        pos_feat = np.concatenate([xyz, normals], axis=-1).astype(np.float32)

        return torch.from_numpy(pos_feat), (
            frame["qpos"],
            frame["object_id"],
            torch.from_numpy(rot_mat),
            frame["scale"],
        )

    @staticmethod
    def default_samples_per_job() -> int:
        return 32

    @staticmethod
    def get_dataset_metadata() -> DatasetMetadata:
        return DatasetMetadata(
            link="https://huggingface.co/datasets/GaussionZhong/DexGrasp-Anything",
            split_description="RealDex test split (19 object categories)",
        )


@lru_cache(maxsize=1)
def load_qpos_catalog_and_names() -> tuple[dict[str, torch.Tensor], tuple[str, ...]]:
    """
    `RealDexDataset(catalog_only=True)`'s catalog/names, cached: the
    evaluator calls this once per model variant being compared (torch,
    tflite, qnn_dlc, ...), and re-downloading/-parsing grasp data each time
    would be wasted work since it's identical across variants.
    """
    dataset = RealDexDataset(catalog_only=True)
    return dataset.object_qpos_catalog, tuple(dataset.object_names)
