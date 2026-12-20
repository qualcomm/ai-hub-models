# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""nuScenes dataset adapter for BEVFormer-tiny (calibration and accuracy evaluation)."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
from nuscenes.can_bus.can_bus_api import NuScenesCanBus
from nuscenes.eval.common.utils import Quaternion, quaternion_yaw
from torch.utils.data import DataLoader

from qai_hub_models.datasets.nuscenes.nuscenes import (
    NUSCENE_FILE,
    NUSCENE_ID,
    NUSCENE_VERSION,
    NUSCENES_PRIVATE_ASSET,
    NuscenesDatasetBase,
    NuScenesSampleInfo,
)
from qai_hub_models.extern.mmcv import patch_mmcv_no_extensions
from qai_hub_models.models.bevformer.constants import (
    CAM_NAMES,
    IMAGE_SCALE,
    IMG_CHANNELS,
    IMG_H,
    IMG_MEAN,
    IMG_STD,
    IMG_W,
    NUM_CAMS,
    SIZE_DIVISOR,
)
from qai_hub_models.utils.base_dataset import DatasetMetadata, DatasetSplit
from qai_hub_models.utils.input_spec import TensorSpec
from qai_hub_models.utils.private_asset_loaders import CachedPrivateDatasetAsset

# mmcv supplies the image ops (imread/imnormalize/imresize) that reproduce the
# BEVFormer test-time preprocessing bit-exactly. Imported under
# patch_mmcv_no_extensions so mmcv-lite loads without its compiled C extensions
# -- only image utilities are used here, no native ops.
with patch_mmcv_no_extensions():
    import mmcv

_NUSCENE_CANBUS_S3_VERSION = 3
NUSCENES_CANBUS_ASSET = CachedPrivateDatasetAsset(
    f"qai-hub-models/datasets/nuscenes/v{_NUSCENE_CANBUS_S3_VERSION}/can_bus.zip",
    NUSCENE_ID,
    NUSCENE_VERSION,
    f"data/{NUSCENE_FILE}/can_bus.zip",
    installation_steps=[
        "Create an account and login in https://www.nuscenes.org/nuscenes#download",
        "Download v1.0-mini.tgz and the CAN bus expansion (can_bus.zip) from the website.",
    ],
    configure_files=["v1.0-mini.tgz", "can_bus.zip"],
)


@dataclass
class BEVFormerSampleInfo(NuScenesSampleInfo):
    """NuScenesSampleInfo + the temporal fields BEVFormer needs.

    The base dataclass carries token / cams / lidar2ego / ego2global; BEVFormer
    additionally needs scene_token + frame_idx (to order frames and reset
    prev_bev at scene boundaries) and the raw can_bus vector.
    """

    scene_token: str = ""
    frame_idx: int = 0
    can_bus: np.ndarray | None = None


class NuscenesBEVFormerDataset(NuscenesDatasetBase):
    """nuScenes dataset yielding BEVFormer-tiny sensor inputs.

    Used for both quantization calibration (``quantize.py``) and accuracy
    evaluation.  Always yields ``(image, can_bus_absolute, lidar2img, frame_idx)``
    as model inputs; temporal state (can_bus delta, use_prev_bev, prev_bev carry)
    is managed by ``TemporalRollout`` inside the app's ``run_model_for_eval`` or
    the calibration callback -- never duplicated in the dataset.

    Parameters
    ----------
    source_dataset_file
        Optional path to a pre-extracted nuScenes root.  When ``None`` the
        dataset auto-fetches ``v1.0-mini.tgz`` from the S3 asset store.
    split
        ``DatasetSplit.VAL`` (default, 81 mini_val frames across 2 scenes)
        or ``DatasetSplit.TRAIN`` (323 mini_train frames across 8 scenes).
    """

    def __init__(
        self,
        source_dataset_file: str | None = None,
        split: DatasetSplit = DatasetSplit.VAL,
    ) -> None:
        # BEVFormer-tiny is single-shape: the image spec is fixed at
        # (6, 3, 480, 800) (resize + lidar2img use the fixed IMAGE_SCALE, and the
        # model only accepts this shape), so the dataset takes no input_spec.
        super().__init__(
            source_dataset_file=source_dataset_file,
            split=split,
            input_spec={
                "image": TensorSpec(
                    shape=(NUM_CAMS, IMG_CHANNELS, IMG_H, IMG_W), dtype="float32"
                )
            },
        )
        # nuScenes-devkit split name the evaluator loads ground truth from.
        # DatasetSplit.VAL -> mini_val (81 frames); TRAIN -> mini_train (323).
        self.eval_split = "mini_train" if split == DatasetSplit.TRAIN else "mini_val"

    @staticmethod
    def get_dataset_metadata() -> DatasetMetadata:
        """Which nuScenes split backs the reported numbers vs calibration.

        The base NuscenesDatasetBase description ("v1.0-mini validation scenes")
        does not distinguish BEVFormer's eval vs calibration splits, which are
        deliberately disjoint.
        """
        return DatasetMetadata(
            link="https://www.nuscenes.org/nuscenes",
            split_description=(
                "Reported accuracy uses the v1.0-mini validation split "
                "(mini_val: 81 frames / 2 scenes). Quantization calibration "
                "uses the disjoint mini_train split (323 frames / 8 scenes)."
            ),
        )

    @staticmethod
    def default_num_calibration_samples() -> int:
        """Full mini_train split (323 frames).

        Provided for consistency with the base-class API; the standard
        in-pipeline quantize flow would read this. BEVFormer's actual
        calibration runs through ``quantize.py``'s own scene-ordered temporal
        loop (``DEFAULT_NUM_CALIB_FRAMES``, same value), not this sampler, so in
        practice this value is never consumed by the BEVFormer quantize path.
        """
        return 323

    def _download_data(self) -> None:
        """Fetch the mini data AND the CAN-bus expansion.

        BEVFormer requires the nuScenes CAN-bus expansion (for
        ``can_bus[7:16]`` velocity/accel/rotation-rate).  It is a separate S3
        asset from ``v1.0-mini.tgz`` and is extracted alongside it so it lands
        as ``<dataroot>/can_bus/``.  The CAN asset is mandatory: silently
        zeroing ``[7:16]`` changes both the calibration encodings and the
        reported accuracy without any obvious error, so a missing asset must
        fail loudly with configure instructions.
        """
        NUSCENES_PRIVATE_ASSET.fetch(extract=True, local_path=self.source_dataset_file)
        NUSCENES_CANBUS_ASSET.fetch(extract=True)

    @classmethod
    def configure(cls, files: list[str | os.PathLike]) -> None:
        """Install the nuScenes mini data and the CAN-bus expansion.

        Expects two files in order: the v1.0-mini.tgz archive and the
        can_bus.zip expansion.  Both are installed from the supplied local
        paths (no S3 fetch); see ``_download_data`` for why CAN is mandatory.
        """
        if len(files) != 2:
            raise ValueError(
                f"{cls.__name__}.configure expects 2 file(s) "
                f"(v1.0-mini.tgz, can_bus.zip), got {len(files)}."
            )
        # Install the CAN-bus expansion from the supplied local zip (files[1]),
        # NOT from S3 -- extracting via the asset's configured path lands it at
        # <dataroot>/can_bus/, where NuScenesCanBus looks. Must run before the
        # constructor below, whose _fill_infos reads the CAN data. The mini
        # data (files[0]) is installed by the constructor via source_dataset_file.
        NUSCENES_CANBUS_ASSET.fetch(extract=True, local_path=str(files[1]))
        cls(source_dataset_file=str(files[0]))

    def _fill_infos(  # type: ignore[override]
        self, scenes: list[str]
    ) -> list[BEVFormerSampleInfo]:
        """Build per-sample infos with BEVFormer temporal metadata + can_bus.

        Overrides the base to also capture scene_token, frame_idx (temporal
        order; resets to 0 when the scene changes) and the ego-pose-derived
        can_bus vector. Sensor transforms reuse the base ``obtain_sensor2top``.

        Parameters
        ----------
        scenes
            List of scene names belonging to the requested split.

        Returns
        -------
        list[BEVFormerSampleInfo]
            One entry per sample in scene-temporal order.
        """
        # CAN-bus expansion handle for can_bus[7:16] (velocity/accel/rotation-rate).
        # The fetch is here (not only in _download_data) because the base
        # download_data() short-circuits when the mini data already validates on
        # disk -- so an existing v1.0-mini cache would otherwise never trigger
        # the CAN fetch. fetch() is idempotent (no-op once extracted).
        # The CAN asset is mandatory -- see _download_data for the rationale.
        if not (self.data_path / "can_bus").is_dir():
            NUSCENES_CANBUS_ASSET.fetch(extract=True)
        self.nusc_can = NuScenesCanBus(dataroot=str(self.data_path))

        infos: list[BEVFormerSampleInfo] = []
        all_scene = {s["token"]: s["name"] for s in self.nusc.scene}
        frame_idx = 0
        prev_scene_token = None

        for sample in self.nusc.sample:
            if all_scene[sample["scene_token"]] not in scenes:
                continue

            if sample["scene_token"] != prev_scene_token:
                frame_idx = 0
                prev_scene_token = sample["scene_token"]

            sd_rec = self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            cs_record = self.nusc.get(
                "calibrated_sensor", sd_rec["calibrated_sensor_token"]
            )
            pose_record = self.nusc.get("ego_pose", sd_rec["ego_pose_token"])

            can_bus = self._build_can_bus(pose_record, sample)

            info = BEVFormerSampleInfo(
                token=sample["token"],
                cams={},
                lidar2ego_translation=cs_record["translation"],
                lidar2ego_rotation=cs_record["rotation"],
                ego2global_translation=pose_record["translation"],
                ego2global_rotation=pose_record["rotation"],
                scene_token=sample["scene_token"],
                frame_idx=frame_idx,
                can_bus=can_bus,
            )

            l2e_r = info.lidar2ego_rotation
            l2e_t = info.lidar2ego_translation
            e2g_r = info.ego2global_rotation
            e2g_t = info.ego2global_translation
            l2e_r_mat = Quaternion(l2e_r).rotation_matrix
            e2g_r_mat = Quaternion(e2g_r).rotation_matrix

            for cam in CAM_NAMES:
                cam_token = sample["data"][cam]
                _, _, cam_intrinsic = self.nusc.get_sample_data(cam_token)
                cam_info = self.obtain_sensor2top(
                    cam_token, l2e_t, l2e_r_mat, e2g_t, e2g_r_mat, cam
                )
                cam_info.update(cam_intrinsic=cam_intrinsic)
                info.cams[cam] = cam_info

            infos.append(info)
            frame_idx += 1

        return infos

    def _build_can_bus(self, pose_record: dict, sample: dict) -> np.ndarray:
        """ego2global pose + CAN-bus expansion -> can_bus[18].

        Mirrors the BEVFormer data pipeline: [:3]=translation, [3:7]=rotation,
        [7:16]=accel(3)+rotation_rate(3)+velocity(3) from the CAN-bus expansion,
        [-2]=patch angle (rad), [-1]=patch angle (deg).

        [7:16] is read from ``self.nusc_can`` (the nuScenes CAN-bus expansion)
        via the nuScenes devkit: the last 'pose' message with
        ``utime <= sample timestamp``. These 9 slots stay zero only for scenes
        in the devkit CAN-bus blacklist (no CAN data); the CAN expansion is
        otherwise mandatory (see ``_download_data``).

        NOTE: [3:7] intentionally holds the quaternion's scalar (w) component
        broadcast across all 4 slots -- NOT the full [w, x, y, z]. This matches
        the reference BEVFormer pipeline, which does ``can_bus[3:7] =
        Quaternion(...)``: ``pyquaternion.Quaternion`` defines ``__float__``
        (returns w) but is not iterable, so numpy assigns ``float(q)`` and
        broadcasts it. The checkpoint's encodings and golden inputs were
        produced this way (verified: golden ``can_bus[3:7]`` has all 4 slots
        equal), so using ``rotation.elements`` here would diverge from golden.

        Parameters
        ----------
        pose_record
            nuScenes ``ego_pose`` record with ``translation`` and ``rotation``.
        sample
            nuScenes ``sample`` record (provides ``scene_token`` + ``timestamp``
            used to look up the matching CAN-bus pose message).

        Returns
        -------
        np.ndarray
            (18,) float32 can_bus vector.
        """
        can_bus = np.zeros(18, dtype=np.float32)
        rotation = Quaternion(pose_record["rotation"])
        can_bus[:3] = pose_record["translation"]
        # Scalar (w) broadcast into all 4 slots -- matches the reference, which
        # assigns a non-iterable Quaternion into can_bus[3:7] (numpy uses
        # __float__). Do NOT use rotation.elements; see the NOTE above.
        can_bus[3:7] = float(rotation)
        can_bus[7:16] = self._get_can_bus_motion(sample)
        patch_angle = quaternion_yaw(rotation) / np.pi * 180
        if patch_angle < 0:
            patch_angle += 360
        can_bus[-2] = patch_angle / 180 * np.pi
        can_bus[-1] = patch_angle
        return can_bus

    def _get_can_bus_motion(self, sample: dict) -> np.ndarray:
        """Return can_bus[7:16] = accel(3)+rotation_rate(3)+velocity(3) or zeros.

        Reproduces the reference BEVFormer CAN-bus lookup *including its
        off-by-one behaviour*: the loop finds the last pose with
        ``utime <= sample timestamp``, but the reference then reads the motion
        fields (accel/rotation_rate/vel) from the loop variable ``pose``, which
        after a ``break`` is the FIRST pose *exceeding* the timestamp (one past
        the match). We reproduce that exactly so can_bus[7:16] matches the
        checkpoint the encodings were derived from, bit-for-bit. (If the loop
        never breaks -- all poses within timestamp -- ``pose`` is the last
        element, so there is no offset in that case.)

        Returns zeros only for scenes in the devkit's CAN-bus blacklist (which
        genuinely have no CAN data). The CAN expansion itself is mandatory, so
        any other lookup failure propagates rather than silently zeroing.

        Parameters
        ----------
        sample
            nuScenes ``sample`` record (``scene_token`` + ``timestamp``).

        Returns
        -------
        np.ndarray
            (9,) float32 motion vector for can_bus[7:16].
        """
        motion = np.zeros(9, dtype=np.float32)
        scene_name = self.nusc.get("scene", sample["scene_token"])["name"]
        # Scenes in the devkit's CAN-bus blacklist genuinely have no CAN data, so
        # zeros are expected there (that is the only silent-zero case). Any other
        # get_messages failure propagates: CAN is mandatory (see _download_data),
        # and silently zeroing would shift calibration + accuracy with no error.
        scene_id = int(scene_name[-4:])
        if scene_id in self.nusc_can.can_blacklist:
            return motion
        pose_list = self.nusc_can.get_messages(scene_name, "pose")
        if not pose_list:
            return motion
        # Find the matched pose (last with utime <= timestamp); `pose` is the
        # loop variable, left pointing one past the match after a break -- the
        # reference BEVFormer behaviour we intentionally reproduce so the
        # calibration ranges match the source checkpoint.
        pose = pose_list[0]
        for pose in pose_list:
            if pose["utime"] > sample["timestamp"]:
                break
        motion[0:3] = pose["accel"]
        motion[3:6] = pose["rotation_rate"]
        motion[6:9] = pose["vel"]
        return motion

    def _build_lidar2img(self, info: BEVFormerSampleInfo) -> np.ndarray:
        """Per-camera lidar->image projection, scaled for the 0.5 resize.

        lidar2img = scale_0.5 @ (viewpad(cam_intrinsic) @ lidar2cam_rt.T).
        Returns (6, 4, 4) float32.

        Parameters
        ----------
        info
            Sample info carrying the per-camera sensor transforms.

        Returns
        -------
        np.ndarray
            (6, 4, 4) float32 projection matrices, one per camera.
        """
        scale = np.eye(4, dtype=np.float64)
        scale[0, 0] = IMAGE_SCALE
        scale[1, 1] = IMAGE_SCALE

        mats = []
        for cam in CAM_NAMES:
            cam_info = info.cams[cam]
            lidar2cam_r = np.linalg.inv(cam_info["sensor2lidar_rotation"])
            lidar2cam_t = cam_info["sensor2lidar_translation"] @ lidar2cam_r.T
            lidar2cam_rt = np.eye(4)
            lidar2cam_rt[:3, :3] = lidar2cam_r.T
            lidar2cam_rt[3, :3] = -lidar2cam_t

            intrinsic = np.array(cam_info["cam_intrinsic"])
            viewpad = np.eye(4)
            viewpad[: intrinsic.shape[0], : intrinsic.shape[1]] = intrinsic

            lidar2img_rt = scale @ (viewpad @ lidar2cam_rt.T)
            mats.append(lidar2img_rt)

        return np.stack(mats).astype(np.float32)

    def _load_image(self, info: BEVFormerSampleInfo) -> np.ndarray:
        """Load 6 cameras -> (6, 3, 480, 800) ImageNet-normalized float32.

        Reproduces the BEVFormer test pipeline exactly (verified bit-exact vs
        the golden .raw frames): mmcv.imread (BGR) ->
        imnormalize(mean, std, to_rgb=True) -> imresize scale 0.5 (cv2
        bilinear) -> pad to /32 (480x800).  The normalize-before-resize order
        and cv2 (not PIL) interpolation both matter for bit-exactness.

        Parameters
        ----------
        info
            Sample info carrying the per-camera image paths.

        Returns
        -------
        np.ndarray
            (6, 3, 480, 800) float32, ImageNet-normalised, RGB, (cam,C,H,W).
        """
        imgs = []
        for cam in CAM_NAMES:
            # obtain_sensor2top (base class) stores data_path RELATIVE TO THE CWD
            # when the cache sits under it (nuscenes.py get_sample_data_path +
            # cwd strip), so prepending self.data_path would double the prefix
            # (<data_path>/.qaihm/datasets/...) and fail depending on where we run
            # from. Resolve against the CWD it was made relative to -> always an
            # absolute path, independent of the working directory.
            path = os.path.abspath(info.cams[cam]["data_path"])

            arr = mmcv.imread(path).astype(np.float32)  # BGR, (H, W, 3)
            arr = mmcv.imnormalize(arr, IMG_MEAN, IMG_STD, to_rgb=True)
            h, w = arr.shape[:2]
            arr = mmcv.imresize(
                arr,
                (int(w * IMAGE_SCALE), int(h * IMAGE_SCALE)),
                return_scale=False,
            )

            arr = mmcv.impad_to_multiple(arr, SIZE_DIVISOR)
            imgs.append(arr.transpose(2, 0, 1))  # (3, H, W)

        return np.stack(imgs).astype(np.float32)  # (6, 3, 480, 800)

    def get_dataloader(
        self,
        num_samples: int,
        samples_per_job: int | None = None,
        seed: int | None = None,
    ) -> DataLoader:
        """Force batch size 1 for the scene-ordered temporal rollout.

        Each step is exactly one frame (prev_bev feeds the next frame; on-device
        this is one inference job per frame), so override any requested
        samples_per_job to 1.
        """
        return super().get_dataloader(num_samples, samples_per_job=1, seed=seed)

    def eval_order(
        self, num_samples: int, samples_per_job: int, seed: int | None = None
    ) -> list[int]:
        """Contiguous, scene-ordered indices (no striding/shuffle).

        BEVFormer's temporal rollout requires frames in scene order so each
        frame's prev_bev / can_bus delta refers to the immediately preceding
        frame; the base class's strided/shuffled order would scramble scenes.
        """
        return list(range(min(num_samples, len(self))))

    def __getitem__(
        self, index: int
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], tuple]:
        """Return BEVFormer sensor inputs + metadata.

        Always yields ``(image, can_bus_absolute, lidar2img, frame_idx)`` as a
        4-tensor input tuple.  Temporal state (use_prev_bev flag, can_bus delta,
        prev_bev carry) is managed by ``TemporalRollout`` inside the app's
        ``run_model_for_eval`` and the calibration callback, using ``frame_idx``
        as the scene-boundary signal (resets to 0 at each new scene).

        The metadata tuple always has 7 elements so the evaluator can project
        boxes into the global frame; calibration ignores the extra transforms.
        """
        info = self.data_infos[index]
        assert isinstance(info, BEVFormerSampleInfo)
        assert info.can_bus is not None, "can_bus is always set by _fill_infos"
        image = torch.from_numpy(self._load_image(info))
        can_bus = torch.from_numpy(info.can_bus.astype(np.float32))
        lidar2img = torch.from_numpy(self._build_lidar2img(info)).unsqueeze(0)
        frame_idx = torch.tensor([info.frame_idx], dtype=torch.float32)
        meta = (
            info.token,
            info.scene_token,
            info.frame_idx,
            torch.tensor(info.lidar2ego_translation, dtype=torch.float32),
            torch.tensor(info.lidar2ego_rotation, dtype=torch.float32),
            torch.tensor(info.ego2global_translation, dtype=torch.float32),
            torch.tensor(info.ego2global_rotation, dtype=torch.float32),
        )
        return (image, can_bus, lidar2img, frame_idx), meta
