# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import Callable, Collection, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
import torch
from aimet_common.defs import QuantizationDataType, QuantScheme
from aimet_common.quantsim_config.config_utils import get_path_for_target_config
from aimet_onnx.common import quantsim as qs_module
from aimet_onnx.quantsim import (
    QuantizationSimModel,
    load_encodings_to_sim,
    op_outputs_to_ignore,
)
from mmengine.config import Config
from onnxsim import simplify
from torch import nn
from typing_extensions import Self

if TYPE_CHECKING:
    from qai_hub_models.models.bevformer.dataset import NuscenesBEVFormerDataset
    from qai_hub_models.utils.base_evaluator import BaseEvaluator

from qai_hub_models import (
    Precision,
    SampleInputsType,
)
from qai_hub_models.extern.mmcv import patch_mmcv_no_extensions
from qai_hub_models.models.bevformer.constants import (
    BEV_H,
    BEV_SEQ_LEN,
    BEV_W,
    EMBED_DIMS,
    IMG_CHANNELS,
    IMG_H,
    IMG_W,
    NUM_CAMS,
    NUM_CLASSES,
    NUM_QUERIES,
    zero_prev_bev,
)
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset
from qai_hub_models.utils.base_collection_model import WorkbenchModelCollection
from qai_hub_models.utils.base_model import BaseModel
from qai_hub_models.utils.checkpoint import CheckpointType
from qai_hub_models.utils.input_spec import (
    InputSpec,
    OutputSpec,
    TensorSpec,
    make_torch_inputs,
)
from qai_hub_models.utils.onnx.helpers import ONNXBundle, safe_torch_onnx_export
from qai_hub_models.utils.quantization_aimet_onnx import (
    AIMETOnnxQuantizableMixin,
    set_aimet_log_level,
)

MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 1
DEFAULT_WEIGHTS = "bevformer_tiny_deformable_optimized_exp_86_epoch_24.pth"

MODEL_CKPT = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, DEFAULT_WEIGHTS
)


def denormalize_bbox(normalized_bboxes: torch.Tensor) -> torch.Tensor:
    """Undo the BEVFormer box normalisation; delegates to the clone's util.

    Thin typed wrapper around
    ``projects/mmdet3d_plugin/core/bbox/util.py::denormalize_bbox``.
    The clone's version accepts an unused ``pc_range`` arg (the decoded values
    are already embedded in the input tensors); we pass ``None`` and annotate
    the return type. Imported lazily because the clone module triggers mmcv
    extension loading at import time.

    Input columns:  [cx, cy, log_w, log_l, cz, log_h, sin, cos, vx, vy].
    Output columns: [cx, cy, cz, w, l, h, yaw, vx, vy].
    """
    # patch_mmcv_no_extensions is imported at module top; the clone import stays
    # inside the function because importing it triggers the vendored clone.
    with patch_mmcv_no_extensions():
        from qai_hub_models.models.bevformer.external_repos.bevformer.projects.mmdet3d_plugin.core.bbox.util import (
            denormalize_bbox as _clone_denormalize_bbox,
        )

    return _clone_denormalize_bbox(normalized_bboxes, None)


class TemporalRollout:
    """Inter-frame temporal state for BEVFormer's ``prev_bev`` feedback loop.

    BEVFormer-tiny is temporal: each frame's encoder output ``bev_embed`` is fed
    back as the next frame's ``prev_bev``, and the absolute ``can_bus`` ego pose
    is converted to a per-frame delta -- both reset at scene boundaries. The same
    contract is required by every rollout over scene-ordered frames: the CPU-sim
    and on-device evaluation loops (``evaluator.py``) and the AIMET temporal
    calibration pass (``quantize.py``). Centralising it here keeps the three
    loops bit-identical instead of re-deriving the delta/reset logic each time.

    Usage, once per frame in scene order::

        scene_start = state.begin_frame(can_bus, scene_token)  # mutates can_bus
        output = run_model(prev_bev=state.prev_bev,
                           use_prev_bev=state.use_prev_bev, can_bus=can_bus, ...)
        state.update(output_bev_embed)                          # feed forward
    """

    def __init__(self) -> None:
        self.prev_bev = zero_prev_bev()
        self.use_prev_bev = np.array([0], dtype=np.float32)
        self._prev_pos: np.ndarray = np.zeros(3, dtype=np.float32)
        self._prev_angle = 0.0
        self._prev_scene_token: Any = None
        self._scene_id = 0

    def begin_frame_by_idx(self, can_bus: np.ndarray, frame_idx: int) -> bool:
        """Scene-boundary derivation from ``frame_idx`` (0 = new scene).

        This is the single scene-start rule shared by the eval app's
        ``run_model_for_eval`` and the calibration callback so they can't
        diverge: ``frame_idx == 0`` bumps an internal scene id, which is then
        passed to ``begin_frame``. Over scene-ordered indices ``[0,1,2,3,0,1,2]``
        it yields scene starts ``[T,F,F,F,T,F,F]`` (NOT one per frame -- passing
        the raw ``frame_idx`` as the scene token would reset every frame).
        """
        if frame_idx == 0:
            self._scene_id += 1
        return self.begin_frame(can_bus, self._scene_id)

    def begin_frame(self, can_bus: np.ndarray, scene_token: Any) -> bool:
        """Apply the scene-reset + ``can_bus`` ego-pose delta for this frame.

        ``can_bus`` is modified IN PLACE: at a scene boundary its absolute
        translation (``[:3]``) and yaw (``[-1]``) are zeroed and ``prev_bev`` is
        reset to zeros; within a scene they are replaced by the delta from the
        previous frame.

        Parameters
        ----------
        can_bus
            ``(18,)`` can_bus vector for this frame; mutated in place.
        scene_token
            Scene identifier; a change from the previous frame marks a scene
            start (equivalent to ``frame_idx == 0`` for scene-ordered data).

        Returns
        -------
        bool
            ``True`` if this frame starts a new scene.
        """
        scene_start = scene_token != self._prev_scene_token
        if scene_start:
            self.prev_bev = zero_prev_bev()
            self.use_prev_bev = np.array([0], dtype=np.float32)
            self._prev_pos = can_bus[:3].copy()
            self._prev_angle = float(can_bus[-1])
            can_bus[:3] = 0.0
            can_bus[-1] = 0.0
            self._prev_scene_token = scene_token
        else:
            tmp_pos = can_bus[:3].copy()
            tmp_angle = float(can_bus[-1])
            can_bus[:3] -= self._prev_pos
            can_bus[-1] -= self._prev_angle
            self._prev_pos = tmp_pos
            self._prev_angle = tmp_angle
        return scene_start

    def update(self, bev_embed: Any) -> None:
        """Feed this frame's ``bev_embed`` output back as the next ``prev_bev``."""
        self.prev_bev = np.asarray(bev_embed, dtype=np.float32).reshape(
            1, BEV_H, BEV_W, EMBED_DIMS
        )
        self.use_prev_bev = np.array([1], dtype=np.float32)


# Single cached nuScenes sample used by the demo/test as the frozen input frame.
# Provenance: the token below is a sample from the nuScenes v1.0-mini split. The
# img_/can_bus_/lidar2img_ .raw assets are that frame's tensors as produced by
# the NuscenesBEVFormerDataset preprocessing (6-camera BGR->RGB ImageNet-
# normalized (6,3,480,800) image; a scene-start can_bus with the translation/yaw
# delta zeroed; lidar2img (1,6,4,4) with the 0.5 image-scale baked in) -- i.e.
# exactly the arrays dataset[i] yields for this token, verified bit-exact
# against the reference BEVFormer test pipeline. They are the frozen inputs the
# demo/test feed to forward() with use_prev_bev=0 (single-frame, no temporal
# history).
SAMPLE_TOKEN = "3e8750f331d7499e9b5123e9eb70f2e2"

IMG_INPUT = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, f"img_{SAMPLE_TOKEN}.raw"
)
CAN_BUS_INPUT = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, f"can_bus_{SAMPLE_TOKEN}.raw"
)
LIDAR2IMG_INPUT = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, f"lidar2img_{SAMPLE_TOKEN}.raw"
)


def load_raw(path: str, shape: tuple) -> torch.Tensor:
    """Load a flat float32 ``.raw`` binary file and reshape it.

    Parameters
    ----------
    path
        Path to a ``.raw`` file holding little-endian float32 values.
    shape
        Target shape; the file must contain exactly ``prod(shape)`` values.

    Returns
    -------
    torch.Tensor
        float32 tensor of the given shape.
    """
    data = np.fromfile(path, dtype=np.float32)
    assert data.size == int(np.prod(shape)), (
        f"Shape mismatch for {os.path.basename(path)}: "
        f"got {data.size}, expected {int(np.prod(shape))}"
    )
    return torch.from_numpy(data.reshape(shape))


def load_frame_inputs(
    spec: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fetch the cached single-frame demo inputs from the asset store.

    Parameters
    ----------
    spec
        Input spec (from ``get_input_spec()``) providing the target shapes
        for the image, can_bus, and lidar2img tensors.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        image: (num_cam, 3, H, W) float32 normalized multi-camera images.
        can_bus: (18,) float32 ego-motion vector.
        lidar2img: (1, num_cam, 4, 4) float32 projection matrices.
    """
    image = load_raw(str(IMG_INPUT.fetch()), spec["image"].shape)
    can_bus = load_raw(str(CAN_BUS_INPUT.fetch()), spec["can_bus"].shape)
    lidar2img = load_raw(str(LIDAR2IMG_INPUT.fetch()), spec["lidar2img"].shape)
    return image, can_bus, lidar2img


def _sample_inputs_from_spec(input_spec: InputSpec) -> SampleInputsType:
    """BEVFormer sample inputs: the cached single-frame demo .raw frames.

    Shared by ``BEVFormer`` and ``BEVFormerQuantizable`` ``_sample_inputs_impl``;
    ``use_prev_bev`` / ``prev_bev`` are zeros (scene start / first frame).

    Parameters
    ----------
    input_spec
        Resolved input spec (shapes) to sample for.

    Returns
    -------
    SampleInputsType
        Mapping of input name to a single-element list of numpy arrays.
    """
    image, can_bus, lidar2img = load_frame_inputs(input_spec)
    use_prev_bev = torch.zeros(1)
    return {
        "image": [image.numpy()],
        "use_prev_bev": [use_prev_bev.numpy()],
        "prev_bev": [zero_prev_bev()],
        "can_bus": [can_bus.numpy()],
        "lidar2img": [lidar2img.numpy()],
    }


def _make_bevformer_evaluator() -> BaseEvaluator:
    """Build the shared nuScenes evaluator (used by both model classes).

    Imported lazily to keep the eval stack out of model.py's import path:
    evaluator.py pulls in nuscenes-devkit + pyquaternion (and the dataset pulls
    mmcv), none of which the export/demo paths need. Importing it at module top
    would force every ``import ...bevformer.model`` (demo, export) to require the
    eval dependencies. Not a circular import.
    """
    from qai_hub_models.models.bevformer.evaluator import NuScenesBEVFormerEvaluator

    return NuScenesBEVFormerEvaluator()


def _bevformer_input_spec() -> InputSpec:
    """The single fixed BEVFormer-tiny input spec (6 x 3 x 480 x 800).

    BEVFormer-tiny only runs at the shape its checkpoint and bevformer_tiny
    config were trained/exported at, so the spec takes no shape arguments.
    ``image`` uses its leading axis for the 6 cameras (no batch dim); the
    outputs are fixed at batch 1 (see get_output_spec); ``prev_bev`` / ``lidar2img``
    carry a literal batch-1 axis -- a batch dim would imply a batched export path
    the weights do not support.
    """
    return {
        "image": TensorSpec(
            shape=(NUM_CAMS, IMG_CHANNELS, IMG_H, IMG_W), dtype="float32"
        ),
        "use_prev_bev": TensorSpec(shape=(1,), dtype="float32"),
        "prev_bev": TensorSpec(shape=(1, BEV_H, BEV_W, EMBED_DIMS), dtype="float32"),
        "can_bus": TensorSpec(shape=(18,), dtype="float32"),
        "lidar2img": TensorSpec(shape=(1, 6, 4, 4), dtype="float32"),
    }


class BEVFormer(BaseModel):
    def __init__(self, core: nn.Module) -> None:
        super().__init__()
        self.core = core

    @classmethod
    def from_pretrained(  # type: ignore[override]
        cls,
        ckpt: str | None = None,
        aimet_encodings: str | os.PathLike | None = "DEFAULT",
        precision: Precision = Precision.float,
    ) -> BEVFormer | BEVFormerQuantizable:
        """Build BEVFormer (float) or the mixed-precision BEVFormerQuantizable.

        Precision dispatch (single-dir, per the design):
          * ``Precision.float`` (default): the float PyTorch model (demo.py /
            test.py / float export), loaded from ``ckpt`` -- or the published
            checkpoint when ``ckpt`` is None. ``aimet_encodings`` is ignored.
          * ``Precision.mixed_with_float``: a ``BEVFormerQuantizable`` built from
            the AIMET manual-mixed-precision (MMP) encodings given by
            ``aimet_encodings`` -- a local ``model.encodings`` path, or
            ``"DEFAULT"`` to fetch the published assets from the asset store.
            Most tensors int8, sensitivity-selected nodes int16/fp16 (the
            floating-point tensors are why this is ``mixed_with_float``, not
            ``w8a16``). ``ckpt`` is ignored.
          * any other precision: raises ``ValueError`` (the only quantized
            variant is this MMP recipe; a uniform w8a8/w8a16 is not available).
        """
        if precision not in (Precision.float, Precision.mixed_with_float):
            raise ValueError(
                "BEVFormer provides one quantized variant: a manual "
                "mixed-precision recipe (mostly w8a8, with sensitive nodes in "
                "w8a16/fp16) exposed under Precision.mixed_with_float. Other "
                "precisions (e.g. a uniform w8a8/w8a16) are not available; got "
                f"{precision}."
            )
        if precision == Precision.mixed_with_float:
            # Builds from aimet_encodings (a local model.encodings path, or
            # "DEFAULT" -> the published assets in the store); ckpt is float-only.
            # Raise rather than silently ignore a ckpt, so `--ckpt model.encodings`
            # can't masquerade as a quantized export -- use --aimet-encodings.
            if ckpt is not None:
                raise ValueError(
                    "ckpt is not used for Precision.mixed_with_float (the quantized "
                    "model is built from AIMET encodings). Pass the encodings via "
                    "aimet_encodings (CLI: --aimet-encodings), not --ckpt."
                )
            return BEVFormerQuantizable.from_pretrained(aimet_encodings=aimet_encodings)

        ckpt = str(MODEL_CKPT.fetch()) if ckpt is None else ckpt

        # torch's MKL-DNN (oneDNN) has a bug on CPUs without AVX-512 (e.g. AMD
        # EPYC) that SIGFPEs in Conv2d with kernel >= 4x4 -- which the ResNet
        # backbone's 7x7 stem conv hits. Disabling MKL-DNN falls back to native
        # PyTorch kernels with identical numerics (same fix as rf_detr/siglip2).
        torch.backends.mkldnn.set_flags(_enabled=False)

        # The BEVFormer plugin modules call mmcv's ext_loader.load_ext('_ext')
        # at import time, and MODELS.build instantiates ops that do the same.
        # mmcv-lite 2.1.0 from PyPI ships without the compiled _ext, so run both
        # inside patch_mmcv_no_extensions(), which stubs the loader and swaps
        # in a torchvision NMS fallback.
        with patch_mmcv_no_extensions():
            import mmcv.ops  # noqa: F401
            from mmdet3d.registry import MODELS
        from mmengine.runner import load_checkpoint

        with patch_mmcv_no_extensions():
            # First import of the external repo triggers the shallow clone +
            # patch; importing the plugin registers BEVFormer's custom modules
            # into mmengine's MODELS registry so MODELS.build can resolve the
            # config `type=` names. The optimized attention modules live in
            # model_patches (repo convention: whole-new modules are injected here,
            # not as new files in the .diff); they self-register in the MODELS
            # registry on import, so this must run before MODELS.build. The
            # clone's modules/__init__ imports the same module (idempotent).
            from qai_hub_models.models.bevformer import model_patches  # noqa: F401

            from .external_repos import EXTERNAL_REPO_PATHS
            from .external_repos.bevformer.projects import (  # noqa: F401
                mmdet3d_plugin,
            )

            cfg = Config.fromfile(
                str(
                    EXTERNAL_REPO_PATHS["bevformer"]
                    / "projects/configs/bevformer/bevformer_tiny_baseline_optimized.py"
                ),
                lazy_import=False,
            )
            cfg.model.train_cfg = None
            model = MODELS.build(cfg.model)
            # The patched detector's forward() branches on
            # self.export_model: when True it routes to forward_export
            # (the trace-friendly img/use_prev_bev/prev_bev/can_bus/
            # lidar2img signature) instead of the train/test path.
            model.export_model = True

            load_checkpoint(model, ckpt, map_location="cpu")
            model.eval()
        return cls(model)

    def forward(
        self,
        image: torch.Tensor,
        use_prev_bev: torch.Tensor,
        prev_bev: torch.Tensor,
        can_bus: torch.Tensor,
        lidar2img: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run BEVFormer inference for a single frame.

        Note
        ----
        ``forward`` does NOT normalize the input. ``image`` must already be
        ImageNet mean/std normalized (mean [123.675, 116.28, 103.53], std
        [58.395, 57.12, 57.375]); passing raw [0, 255] pixels runs without
        error but silently degrades accuracy. Normalization is deliberately
        kept in the preprocessing (the dataset and ``sample_inputs``), not
        inside ``forward``: the published w8a16 encodings were calibrated on the
        already-normalized range, so folding normalization into the graph would
        change the exported ONNX and require regenerating + re-validating those
        encodings (int16 hit-set / PSNR / latency). The trade-off is that every
        caller -- the dataset, ``sample_inputs`` and any on-device driver -- must
        feed pre-normalized images. Constants ``IMG_MEAN`` / ``IMG_STD`` are
        defined in ``constants.py``.

        Parameters
        ----------
        image
            (num_cam, 3, H, W) = (6, 3, 480, 800) float32. RGB multi-camera
            images in CAM_NAMES order (CAM_FRONT, CAM_FRONT_RIGHT,
            CAM_FRONT_LEFT, CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT), already
            ImageNet mean/std normalized (see Note above).
        use_prev_bev
            (1,) float32. Flag: 0.0 = scene start (ignore prev_bev),
            1.0 = use prev_bev for temporal attention.
        prev_bev
            (1, BEV_H, BEV_W, EMBED_DIMS) = (1, 50, 50, 256) float32. BEV feature map
            from the previous frame. Ignored when use_prev_bev == 0.
        can_bus
            (18,) float32. Per-frame ego-motion vector. NOTE this is the
            per-frame DELTA consumed by temporal attention, not the absolute
            pose the dataset returns: the temporal driver (``TemporalRollout``)
            subtracts the previous frame's translation (``[0:3]``) and yaw
            (``[17]``) and zeros them at scene starts; the remaining fields pass
            through. Layout (reference BEVFormer encoding): ``[0:3]`` translation
            (m), ``[3:7]`` the ego-pose quaternion's w component repeated into
            all four slots, ``[7:16]`` CAN-bus accel(3) + rotation_rate(3) +
            velocity(3), ``[16]`` yaw (rad), ``[17]`` yaw (deg).
        lidar2img
            (1, num_cam, 4, 4) float32. Per-camera lidar-to-image projection
            matrices, pre-multiplied by the 0.5 image-scale factor so they map
            lidar points to the 480x800 (half-resolution) feature grid.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            bev_embed: (BEV_SEQ_LEN, 1, EMBED_DIMS) = (2500, 1, 256) float32.
            Flattened BEV feature grid; the 2500 rows are the BEV_H x BEV_W cells
            in row-major order (row = index // BEV_W, col = index % BEV_W), each a
            EMBED_DIMS=256 feature vector.
            all_cls_scores: (1, 1, 900, 10) float32. Per-query class logits
            for the 10 nuScenes detection categories (pre-sigmoid).
            all_bbox_preds: (1, 1, 900, 10) float32. Per-query box parameters,
            column layout [cx, cy, log_w, log_l, cz, log_h, sin_rot, cos_rot,
            vx, vy], already in the LiDAR frame: cx, cy, cz are metres (the head
            scales them by PC_RANGE); log_w, log_l, log_h are natural logs of the
            size in metres; sin_rot/cos_rot give the yaw; vx, vy are m/s. No
            further scaling is needed (``denormalize_bbox`` only exp()s the sizes
            and atan2()s the rotation).
        """
        out = self.core(image, use_prev_bev, prev_bev, can_bus, lidar2img)
        return (out["bev_embed"], out["all_cls_scores"], out["all_bbox_preds"])

    def _sample_inputs_impl(
        self, input_spec: InputSpec | None = None
    ) -> SampleInputsType:
        """Real calibration inputs: the cached single-frame demo .raw frames.

        Parameters
        ----------
        input_spec
            Input spec to sample for. Defaults to get_input_spec().

        Returns
        -------
        SampleInputsType
            Mapping of input name to a single-element list of numpy arrays.
        """
        return _sample_inputs_from_spec(input_spec or self.get_input_spec())

    def get_input_spec(self) -> InputSpec:
        return _bevformer_input_spec()

    def get_output_spec(self) -> OutputSpec:
        return {
            "bev_embed": TensorSpec(
                shape=(BEV_SEQ_LEN, 1, EMBED_DIMS), dtype="float32"
            ),
            "all_cls_scores": TensorSpec(
                shape=(1, 1, NUM_QUERIES, NUM_CLASSES), dtype="float32"
            ),
            "all_bbox_preds": TensorSpec(
                shape=(1, 1, NUM_QUERIES, NUM_CLASSES), dtype="float32"
            ),
        }

    def serialize(
        self,
        output_dir: str | os.PathLike,
        input_spec: InputSpec | None = None,
    ) -> Path:
        """Export the model to ONNX (opset 17).

        Overrides the base-class serialization because BEVFormer uses a
        custom ``ScatterND`` autograd Function (with a ``symbolic`` method
        for ONNX) that ``torch.export`` cannot trace. ONNX export via
        ``safe_torch_onnx_export`` handles the custom op correctly through its
        registered ONNX symbolic.

        Parameters
        ----------
        output_dir
            Directory where the exported ``.onnx`` file will be written.
        input_spec
            Input specification defining tensor shapes and dtypes.
            Defaults to ``get_input_spec()``.

        Returns
        -------
        Path
            Absolute path to the exported ``.onnx`` file.
        """
        input_spec = input_spec or self.get_input_spec()
        output_path = Path(output_dir) / f"{self.name}.onnx"
        self.to("cpu")
        safe_torch_onnx_export(
            self,
            tuple(make_torch_inputs(input_spec)),
            str(output_path),
            input_names=list(input_spec.keys()),
            output_names=self.get_output_names(),
            opset_version=17,
        )
        return output_path


# AIMET (w8a16) consumer: rebuilds a QuantizationSimModel from quantize.py's
# model.onnx and replays model.encodings. aimet_onnx is imported lazily.
DEFAULT_ENCODINGS_SUBFOLDER = "bevformer.aimet"


@contextmanager
def _remove_from_op_outputs_to_ignore(
    op_types: Collection[str],
) -> Generator[None, None, None]:
    """Temporarily remove op types from AIMET's process-global op_outputs_to_ignore.

    ``aimet_onnx.quantsim.op_outputs_to_ignore`` is a process-global list; op types
    in it get no output quantizer. BEVFormer needs encodings on some of those
    outputs, so it removes them before building the sim and restores them after --
    otherwise building this sim would permanently change quantization behaviour for
    any other AIMET model in the same process. Kept local to this module to avoid
    editing shared infra.
    """
    removed = [op for op in op_types if op in op_outputs_to_ignore]
    for op in removed:
        op_outputs_to_ignore.remove(op)
    try:
        yield
    finally:
        op_outputs_to_ignore.extend(removed)


def make_bevformer_quant_sim(
    onnx_model: onnx.ModelProto,
    htp_config: str = "htp_quantsim_config_v73",
    activation_bw: int = 16,
    param_bw: int = 8,
    use_cuda: bool = False,
) -> QuantizationSimModel:
    """Build a plain w8a16 QuantizationSimModel for BEVFormer.

    This is the SINGLE source of truth for the BEVFormer sim's quantizer set.
    quantize.py (the producer) and from_pretrained (the consumer) both call it,
    so the quantizers the encodings are calibrated against are exactly the
    quantizers the encodings are replayed into -- otherwise a consumer-only
    quantizer would be left uncalibrated by ``load_encodings_to_sim(strict=False)``.

    No MMP/precision overrides are applied here: the per-tensor precision is
    baked into the .encodings by quantize.py and replayed by
    load_encodings_to_sim in from_pretrained.

    Parameters
    ----------
    onnx_model
        The exported BEVFormer ONNX graph.
    htp_config
        AIMET HTP target-config name.
    activation_bw
        Default activation bitwidth.
    param_bw
        Default parameter bitwidth.
    use_cuda
        Run calibration/sim on CUDA when available. Defaults to False (CPU);
        quantize.py passes ``torch.cuda.is_available()`` to speed up calibration.
        This does not affect the quantizer set or the (deterministic min/max)
        calibration result, only where it runs.

    Returns
    -------
    QuantizationSimModel
        Sim whose quantizer set matches the exported .encodings 1:1.
    """
    # MATH_INV_OP_TYPES (see quantize.py) plus Gather/Unsqueeze: their outputs
    # carry encodings in the exported file and must get quantizers here, so
    # remove them from AIMET's process-global op_outputs_to_ignore before building
    # the sim. The shared context manager saves + restores the list so building
    # this sim does not permanently alter quantization for other AIMET models in
    # the same process.
    with _remove_from_op_outputs_to_ignore(
        ("Transpose", "Split", "Tile", "Reshape", "Gather", "Unsqueeze")
    ):
        return QuantizationSimModel(
            model=onnx_model,
            quant_scheme=QuantScheme.post_training_tf,
            default_activation_bw=activation_bw,
            default_param_bw=param_bw,
            default_data_type=QuantizationDataType.int,
            use_cuda=use_cuda,
            config_file=get_path_for_target_config(htp_config),
        )


# ---------------------------------------------------------------------------
# AIMET producer recipe (moved here from quantize.py so make_quant_sim applies it
# and quantize.py stays a thin from_pretrained -> quantize -> save driver):
# manual mixed-precision per-tensor overrides, GridSample -> int8, post-calibration
# GridSample clip, and the model.core ONNX export + temporal calibration callback.
# ---------------------------------------------------------------------------
def _set_op_to_int8(sim: QuantizationSimModel, op: Any, depth: int = 0) -> None:
    # Reaches into QuantizationSimModel internals (get_op_quantizers /
    # _get_closest_enabled_quantizer) deliberately: AIMET's config_file= drives
    # overrides by op-TYPE, but this recipe needs to retarget specific GridSample
    # OPS (and their immediate input/output tensors) by graph position, which the
    # type-level config cannot express. Hand-rolled quantsim access is the only
    # way to pin these individual tensors to int8.
    print(f"Setting {op} to int8")
    _, output_quantizers, _ = sim.get_op_quantizers(op)
    input_quantizers = [sim._get_closest_enabled_quantizer(inp) for inp in op.inputs]
    for quantizer in output_quantizers + input_quantizers:
        if quantizer:
            quantizer.data_type = QuantizationDataType.int
            quantizer.bitwidth = 8

    if depth > 0:
        for child in op.output_ops:
            _set_op_to_int8(sim, child, depth - 1)


def set_grid_samples_to_int8(sim: QuantizationSimModel, depth: int) -> int:
    count = 0
    for op in sim.connected_graph.ordered_ops:
        if op.type == "GridSample":
            count += 1
            _set_op_to_int8(sim, op, depth)
    print(f"set_grid_samples_to_int8: found {count} GridSample op(s)")
    return count


def clip_grid_sample_second_input(sim: QuantizationSimModel) -> None:
    # Call this after compute_encodings.
    for op in sim.connected_graph.ordered_ops:
        if op.type == "GridSample":
            print(f"Clipping {op}")
            iq2 = sim._get_closest_enabled_quantizer(op.inputs[1])
            iq2.clip_and_recompute_encodings(1.25)


def build_mmp_tensor_lists(
    sca_use_topk_query_pruning: bool,
) -> tuple[list[str], list[str]]:
    """Return (mmp_int16_tensors, mmp_fp16bit_tensors) for the MMP recipe."""
    # Having below list of tensor in 8-bit works in AIMET, but loses 1.5%
    # accuracy in QNN. need to understand the reason. So keeping them in 16 bits
    # for now
    mmp_int16_tensors = [
        "cross_attn/Mul_1",
        "cross_attn/Mul_2",
        "cross_attn/Mul_3_",
        "cross_attn/Add_output_0",
        "cross_attn/Add_1_output_0",
        "cross_attn/Sub_output_0",
        "attentions.1/Mul_output",
        # The encoder SCA cross-attn Mul outputs must stay int16 or encoder
        # accuracy collapses (mAP ~25.7 -> ~1.5). On the modern mmdet3d-1.4 /
        # onnxsim stack these are renumbered ".../cross_attn/Mul_1.._4_output_0"
        # (the rc4 stack had a bare ".../cross_attn/Mul_output_0"). Keep ALL of
        # them int16 -- a superset of the sensitive set, so accuracy cannot
        # regress vs the rc4 recipe; Mul_1/2/3_ are already listed above.
        #
        # NOTE: the earlier recipe also listed "attentions.1/Reciprocal" and
        # "cross_attn/Mul_5". Neither exists in the modern simplified graph --
        # the SCA offset-normalizer Reciprocal is constant-folded by onnxsim
        # (spatial_shapes is a constant) and the cross-attn Mul chain tops out at
        # Mul_4 -- so both matched zero quantizers and tripped the MMP guard.
        # Removed: they target nonexistent/folded nodes, so int16 coverage of the
        # sensitive set (Mul_1..Mul_4) is unchanged and accuracy cannot regress.
        "cross_attn/Mul_4",
    ]

    mmp_fp16bit_tensors = [
        "/pts_bbox_head/transformer/encoder/MatMul_",
        "/pts_bbox_head/transformer/encoder/Mul_",
        "/pts_bbox_head/transformer/encoder/Max_output_0",
        "/pts_bbox_head/transformer/encoder/Reciprocal_output_0",
        "/pts_bbox_head/transformer/encoder/Concat_1",
        "/pts_bbox_head/transformer/encoder/Concat_2",
        "/pts_bbox_head/transformer/encoder/Concat_3",
        "/pts_bbox_head/transformer/encoder/Concat_4",
        "/pts_bbox_head/transformer/encoder/Concat_6",
        "attentions.1/Concat_3",
    ]

    if sca_use_topk_query_pruning is True:
        mmp_fp16bit_tensors += ["/attentions.0/Add_1"]

    return mmp_int16_tensors, mmp_fp16bit_tensors


def apply_mmp_overrides(
    sim: QuantizationSimModel,
    sca_use_topk_query_pruning: bool = True,
    min_matches: int = 1,
) -> None:
    """Apply the manual mixed-precision per-tensor overrides."""
    mmp_int16_tensors, mmp_fp16bit_tensors = build_mmp_tensor_lists(
        sca_use_topk_query_pruning
    )

    fp16_hits = dict.fromkeys(mmp_fp16bit_tensors, 0)
    int16_hits = dict.fromkeys(mmp_int16_tensors, 0)
    encoder_quantizers = 0

    for quantizer_name, quantizer in sim.qc_quantize_op_dict.items():
        if "encoder" in quantizer_name:
            encoder_quantizers += 1
            quantizer.bitwidth = 8
            # The public data_type setter is the single source of truth: it sets
            # quant_info.isIntDataType (what drives quantization). (_set_op_to_int8
            # uses the same property.)
            quantizer.data_type = QuantizationDataType.int

            for tensor in mmp_fp16bit_tensors:
                if tensor in quantizer_name:
                    quantizer.bitwidth = 16
                    quantizer.data_type = QuantizationDataType.float
                    fp16_hits[tensor] += 1

            for tensor in mmp_int16_tensors:
                if tensor in quantizer_name:
                    quantizer.bitwidth = 16
                    quantizer.data_type = QuantizationDataType.int
                    int16_hits[tensor] += 1

        if "img_backbone" in quantizer_name or "img_neck" in quantizer_name:
            quantizer.bitwidth = 8

    # ---- Report ----
    print("\n---------------- MMP override hit table ----------------")
    print(f"encoder-scoped quantizers touched: {encoder_quantizers}")
    print("  [fp16 float] substrings:")
    for tensor, n in fp16_hits.items():
        print(f"    {'OK ' if n else 'MISS'} {n:4d}  {tensor}")
    print("  [int16 int] substrings:")
    for tensor, n in int16_hits.items():
        print(f"    {'OK ' if n else 'MISS'} {n:4d}  {tensor}")
    print("--------------------------------------------------------\n")

    # ---- Guard ----
    if encoder_quantizers == 0:
        raise RuntimeError(
            "MMP guard: no 'encoder'-scoped quantizers found in "
            "qc_quantize_op_dict. The generated ONNX graph does not match the "
            "recipe's expected tensor naming; the MMP recipe would silently "
            "no-op. Check the export (scope names like "
            "'/pts_bbox_head/transformer/encoder/...')."
        )

    missing = [
        tensor for tensor, n in {**fp16_hits, **int16_hits}.items() if n < min_matches
    ]
    if missing:
        raise RuntimeError(
            "MMP guard: the following MMP tensor substrings matched fewer than "
            f"{min_matches} quantizer(s), so the recipe would be partially dead "
            "on this export:\n  "
            + "\n  ".join(missing)
            + "\n\nThis usually means the export renamed tensors."
        )


def _export_bevformer_core_onnx(checkpoint: str | None) -> onnx.ModelProto:
    """Export ``model.core`` to a simplified ONNX graph (opset 17).

    Exports the unwrapped mmdet3d detector directly (NOT via serialize() /
    safe_torch_onnx_export, which wrap the BEVFormer nn.Module and prefix every
    tensor with "/core"). The MMP recipe + golden encodings key off the
    un-prefixed tensor names, so this must export ``core`` itself with a plain
    torch.onnx.export; switching to the wrapped path would rename every tensor
    and silently break the recipe + published encodings.
    """
    model = BEVFormer.from_pretrained(ckpt=checkpoint)
    assert isinstance(model, BEVFormer)
    spec = model.get_input_spec()
    inputs = tuple(make_torch_inputs(spec))
    with tempfile.TemporaryDirectory() as td:
        raw_path = os.path.join(td, "model_raw.onnx")
        torch.onnx.export(
            model.core,
            inputs,
            raw_path,
            input_names=list(spec.keys()),
            output_names=["bev_embed", "output_classes", "output_coords"],
            opset_version=17,
            dynamo=False,
        )
        simplified, ok = simplify(onnx.load(raw_path))
    assert ok, "onnxsim.simplify failed its internal check"
    n_gs = sum(1 for n in simplified.graph.node if n.op_type == "GridSample")
    print(f"  simplified: {len(simplified.graph.node)} nodes, {n_gs} GridSample op(s)")
    return simplified


def _disable_encoder_slice_quantizers(sim: QuantizationSimModel) -> None:
    """Leave the encoder's top-level reference-point Slice outputs unquantized.

    These ``/pts_bbox_head/transformer/encoder/Slice*`` outputs carry BEV geometry
    (reference points). The golden / published encodings never quantized them, but
    this AIMET version quantizes Slice outputs by default (older ones ignored
    them), and ``apply_mmp_overrides`` then pins anything "encoder"-scoped to int8.
    int8-quantizing these geometry slices collapses accuracy (mAP ~25.7 -> ~1.5),
    so disable their quantizers to match golden. The per-layer attention Slice ops
    (``/encoder/layers.N/...``) are left untouched -- only the encoder top-level
    ``Slice`` outputs match this prefix. (The consumer path builds these quantizers
    too, but load_encodings_to_sim(strict=False) leaves the golden-absent ones
    disabled, so this producer-side disable keeps the two consistent.)
    """
    prefix = "/pts_bbox_head/transformer/encoder/Slice"
    disabled = 0
    for name, quantizer in sim.qc_quantize_op_dict.items():
        if name.startswith(prefix):
            quantizer.enabled = False
            disabled += 1
    print(f"disabled {disabled} encoder top-level Slice quantizer(s)")


def _make_temporal_forward_pass_callback(
    dataset: NuscenesBEVFormerDataset, n: int
) -> Callable[[Any, Any], None]:
    """compute_encodings callback: temporal calibration over nuScenes frames.

    Feeds each frame's image/can_bus/lidar2img and the PREVIOUS frame's output
    bev_embed as prev_bev (reset to zeros at scene starts). Shares TemporalRollout
    with the evaluator so calibration sees the same prev_bev statistics inference
    does.
    """

    def forward_pass_callback(sim_model: Any, _args: Any = None) -> None:
        print(f"\n-------------- Temporal calibration over {n} frames --------------")
        state = TemporalRollout()
        n_scenes = 0
        for i in range(n):
            (image_t, can_bus_t, lidar2img_t, frame_idx_t), _ = dataset[i]
            image = image_t.numpy().astype(np.float32)
            lidar2img = lidar2img_t.numpy().astype(np.float32)
            can_bus = can_bus_t.numpy().astype(np.float32).copy()

            # Use the shared frame_idx-based scene derivation (bumps an internal
            # scene id only when frame_idx == 0) -- NOT the raw frame_idx as the
            # scene token, which would reset prev_bev every frame and calibrate
            # with no temporal feedback.
            if state.begin_frame_by_idx(can_bus, int(frame_idx_t.item())):
                n_scenes += 1

            output = sim_model.run(
                None,
                {
                    "image": image,
                    "use_prev_bev": state.use_prev_bev,
                    "prev_bev": state.prev_bev,
                    "can_bus": can_bus,
                    "lidar2img": lidar2img,
                },
            )
            # output[0] = bev_embed -> carry forward as next prev_bev (feedback).
            state.update(output[0])
            if (i + 1) % 10 == 0:
                print(f"  calibrated {i + 1}/{n} frames")
        print(f"  done: {n} frames across {n_scenes} scene start(s)")

    return forward_pass_callback


class BEVFormerQuantizable(AIMETOnnxQuantizableMixin, BaseModel):
    """AIMET-encodings-backed BEVFormer for on-device (quantized) export.

    Consumes model.onnx + model.encodings produced by quantize.py -- either from
    a local path (``aimet_encodings=<path>``) or, from the asset store
    (``aimet_encodings="DEFAULT"``).

    The producer path (``from_pretrained(calibrate=True, calib_dataset=...)``)
    builds a fresh sim via ``make_quant_sim`` (export + MMP + GridSample->int8),
    calibrates it through ``quantize()`` / ``_apply_calibration`` (temporal
    rollout + clip), and writes it with ``save_calibrated_checkpoint``.
    """

    model_id = MODEL_ID
    model_asset_version = MODEL_ASSET_VERSION
    # Subfolder in the asset store where model.onnx / model.encodings live
    default_subfolder = DEFAULT_ENCODINGS_SUBFOLDER

    def __init__(
        self,
        sim_model: QuantizationSimModel | None,
        checkpoint: str | None = None,
        calib_dataset: Any = None,
        num_calib_frames: int | None = None,
        use_cuda: bool = False,
        onnx_bundle: ONNXBundle | None = None,
    ) -> None:
        AIMETOnnxQuantizableMixin.__init__(self, sim_model, onnx_bundle=onnx_bundle)
        # BaseModel with no torch core: this model only wraps the AIMET sim.
        BaseModel.__init__(self, None)
        # Producer-path state (None for the consumer path). When calib_dataset is
        # set and sim_model is None, make_quant_sim lazily exports + builds the
        # recipe sim and _apply_calibration drives the temporal rollout.
        self._checkpoint = checkpoint
        self._calib_dataset = calib_dataset
        self._num_calib_frames = num_calib_frames
        self._use_cuda = use_cuda

    @classmethod
    def from_pretrained(
        cls,
        aimet_encodings: str | os.PathLike | None = "DEFAULT",
        checkpoint: str | None = None,
        calibrate: bool = False,
        calib_dataset: Any = None,
        num_calib_frames: int | None = None,
        use_cuda: bool = False,
    ) -> Self:
        """Build the quantized model from AIMET onnx + encodings.

        Parameters
        ----------
        aimet_encodings
            - ``"DEFAULT"``: fetch ``model.onnx`` + ``model.encodings`` from the
               asset store (``default_subfolder``).
            - a filesystem path to a directory containing
              ``<default_subfolder>/model.onnx`` + ``model.encodings`` (what
              quantize.py's ``--output`` writes).
            Ignored when ``calibrate=True`` (the producer builds a fresh,
            uncalibrated sim instead of loading encodings).
        checkpoint
            Producer only: optional float checkpoint .pth to export from.
        calibrate
            When ``True``, return an uncalibrated producer instance: the sim is
            built lazily by ``make_quant_sim`` (export + MMP + GridSample->int8)
            and calibrated via ``quantize()`` / ``_apply_calibration``. Used by
            quantize.py; the on-device/export consumer path leaves this ``False``.
        calib_dataset
            Producer only: scene-ordered ``NuscenesBEVFormerDataset`` driving the
            temporal calibration rollout (passed in to keep nuscenes-devkit out of
            model.py's import path).
        num_calib_frames
            Producer only: number of frames to calibrate over (``None`` = all).
        use_cuda
            Producer only: run calibration on CUDA when available.

        Returns
        -------
        Self
            The AIMET-encodings-backed quantized BEVFormer.
        """
        if calibrate:
            if calib_dataset is None:
                raise ValueError(
                    "from_pretrained(calibrate=True) requires calib_dataset "
                    "(scene-ordered nuScenes frames for the temporal rollout)."
                )
            return cls(
                None,
                checkpoint=checkpoint,
                calib_dataset=calib_dataset,
                num_calib_frames=num_calib_frames,
                use_cuda=use_cuda,
            )

        if aimet_encodings is None:
            raise ValueError(
                "BEVFormerQuantizable requires AIMET encodings; got None. "
                "Pass a local model.encodings path or 'DEFAULT' to use the "
                "asset store."
            )

        # Resolve "DEFAULT" (published asset) or a local AIMET-ONNX checkpoint
        # directory to an ONNXBundle via the shared checkpoint helpers -- the same
        # resolution FromPretrainedMixin.onnx_from_pretrained performs. That mixin
        # isn't on this class's bases, so we use its building blocks directly:
        # CheckpointType.from_checkpoint to classify, ONNXBundle.from_bundle_path
        # to build. A local path is the directory CONTAINING
        # <default_subfolder>/model.onnx + model.encodings (what quantize.py's
        # --output writes).
        ckpt_type = CheckpointType.from_checkpoint(
            str(aimet_encodings), subfolder=cls.default_subfolder
        )
        if ckpt_type == CheckpointType.DEFAULT:
            onnx_path, _ = cls.get_calibrated_aimet_model()
            bundle = ONNXBundle.from_bundle_path(
                Path(onnx_path).parent, model_name="model"
            )
        elif ckpt_type == CheckpointType.AIMET_ONNX_EXPORT:
            bundle = ONNXBundle.from_bundle_path(
                Path(aimet_encodings) / cls.default_subfolder, model_name="model"
            )
        else:
            raise ValueError(
                f"BEVFormerQuantizable requires 'DEFAULT' or a directory containing "
                f"{cls.default_subfolder}/model.onnx + model.encodings; got "
                f"{aimet_encodings!r} ({ckpt_type})."
            )

        onnx_model = bundle.load_onnx_model()
        sim = make_bevformer_quant_sim(onnx_model)
        with set_aimet_log_level(logging.WARN):
            load_encodings_to_sim(sim, str(bundle.aimet_encodings_path), strict=False)

        # QNN HTP INT8 LayerNorm requires the gamma (weight, in[1]) to be
        # UNSIGNED (UFIXED_POINT_8); load_encodings_to_sim restores the stored
        # symmetric (signed) setting, which fails the link job with a datatype
        # VALIDATION_FAILURE. Flip the norm-weight quantizers to asymmetric here,
        # in-memory only -- NOT in quantize.py (the producer): baking unsigned
        # into the encodings diverges from golden and drops the int16 norm-gamma
        # bucket from 20 to 3.
        for name, q in sim.qc_quantize_op_dict.items():
            if "norms." in name and ".weight" in name:
                q.use_symmetric_encodings = False

        # Deploy the published model.onnx + model.encodings verbatim on-device:
        # serialize() -> convert_to_onnx_and_aimet_encodings uses this bundle
        # directly instead of re-exporting the sim via quant_sim.export(). The
        # graph is identical either way, but re-exporting rewrites the encodings
        # into a different schema that drops ~2.5 on-device mAP; passing the
        # bundle keeps the canonical published quantization the recipe was
        # validated against.
        return cls(sim, onnx_bundle=bundle)

    def make_quant_sim(self) -> QuantizationSimModel:
        """Producer-only lazy sim build: export + MMP recipe + GridSample->int8.

        Exports ``model.core`` (un-prefixed tensor names the MMP recipe + published
        encodings key off), builds the plain w8a16 sim, then applies the manual
        mixed-precision per-tensor overrides and pins GridSample ops to int8. The
        encodings produced by ``quantize()`` carry these precisions, so the
        consumer path (which loads encodings) does not re-apply them.
        """
        if self._calib_dataset is None:
            raise RuntimeError(
                "make_quant_sim is producer-only; the consumer path builds the "
                "sim eagerly in from_pretrained. Pass calibrate=True + "
                "calib_dataset to use the producer."
            )
        # Match the encodings format the published asset / consumer expect.
        qs_module.encoding_version = "2.0.0"
        onnx_model = _export_bevformer_core_onnx(self._checkpoint)
        sim = make_bevformer_quant_sim(onnx_model, use_cuda=self._use_cuda)
        apply_mmp_overrides(sim, sca_use_topk_query_pruning=True, min_matches=1)
        set_grid_samples_to_int8(sim, 6)
        _disable_encoder_slice_quantizers(sim)
        return sim

    def get_calibration_data(
        self,
        input_spec: InputSpec | None = None,
        num_samples: int | None = None,
    ) -> SampleInputsType | None:
        # The real calibration is the temporal rollout in _apply_calibration; this
        # returns a single placeholder frame so the inherited quantize() can build
        # a loader (its batch contents are unused by _apply_calibration).
        if self._calib_dataset is None:
            return None
        # Dataset yields the 4-input tuple (image, can_bus_absolute, lidar2img,
        # frame_idx); only the sensor inputs are needed for the placeholder.
        (image, can_bus, lidar2img, _frame_idx), _meta = self._calib_dataset[0]
        return {
            "image": [image.numpy().astype(np.float32)],
            "use_prev_bev": [np.zeros(1, dtype=np.float32)],
            "prev_bev": [zero_prev_bev()],
            "can_bus": [can_bus.numpy().astype(np.float32)],
            "lidar2img": [lidar2img.numpy().astype(np.float32)],
        }

    def _apply_calibration(self, data: Any, num_batches: int) -> None:
        # BEVFormer's calibration is a stateful scene-ordered prev_bev rollout, not
        # a set of independent batches, so drive compute_encodings from the stored
        # nuScenes dataset (ignoring `data`), then clip the GridSample grid input
        # (must run after compute_encodings).
        assert self.quant_sim is not None
        n_total = len(self._calib_dataset)
        n = (
            n_total
            if self._num_calib_frames is None
            else min(self._num_calib_frames, n_total)
        )
        callback = _make_temporal_forward_pass_callback(self._calib_dataset, n)
        self.quant_sim.compute_encodings(
            forward_pass_callback=callback,
            forward_pass_callback_args=None,
        )
        clip_grid_sample_second_input(self.quant_sim)

    def get_input_spec(self) -> InputSpec:
        return _bevformer_input_spec()

    def get_output_spec(self) -> OutputSpec:
        # These names (bev_embed / output_classes / output_coords) are the
        # output tensor names baked into the quantized ONNX graph by quantize.py's
        # torch.onnx.export. The float model returns the mmdet3d head's names
        # (all_cls_scores / all_bbox_preds); matching the two would mean
        # re-exporting + re-publishing the encodings for no functional gain, so
        # the quantized graph keeps its own export names. The evaluator keys off
        # bev_embed (shared by both) for the recurrent feedback.
        return {
            "bev_embed": TensorSpec(
                shape=(BEV_SEQ_LEN, 1, EMBED_DIMS), dtype="float32"
            ),
            "output_classes": TensorSpec(
                shape=(1, 1, NUM_QUERIES, NUM_CLASSES), dtype="float32"
            ),
            "output_coords": TensorSpec(
                shape=(1, 1, NUM_QUERIES, NUM_CLASSES), dtype="float32"
            ),
        }

    def _sample_inputs_impl(
        self, input_spec: InputSpec | None = None, **kwargs: Any
    ) -> SampleInputsType:
        # Reuse the float model's cached single-frame demo inputs.
        return _sample_inputs_from_spec(input_spec or self.get_input_spec())


class BEVFormerCollection(WorkbenchModelCollection):
    """BEVFormer as a 1-component collection model.

    Wraps the single BEVFormer (float) / BEVFormerQuantizable (w8a16) component so
    the recipe routes through the shared collection pipeline: export via the
    per-component compile/link path, and accuracy eval via the app's
    ``run_model_for_eval`` seam (``app.py``) instead of a bespoke loop. All
    per-component methods (input/output spec, serialize, hub options) are
    delegated to the wrapped component by ``WorkbenchModelCollection``; this
    class only adds the collection-level construction + evaluator wiring.

    BEVFormer is temporal/recurring: each frame's ``bev_embed`` output feeds the
    next frame's ``prev_bev`` input; the shared eval driver runs recurring models
    serially (gated on the app's ``is_recurring``) so the app can carry that
    state across frames.
    """

    model_id = MODEL_ID
    model_asset_version = MODEL_ASSET_VERSION

    @classmethod
    def from_pretrained(
        cls,
        ckpt: str | None = None,
        aimet_encodings: str | os.PathLike | None = "DEFAULT",
        precision: Precision = Precision.float,
    ) -> BEVFormerCollection:
        component = BEVFormer.from_pretrained(
            ckpt=ckpt, aimet_encodings=aimet_encodings, precision=precision
        )
        return cls({"bevformer": component})

    def get_component_mixed_precision(
        self, component_name: str, precision: Precision
    ) -> Precision:
        """Per-component precision for the mixed-precision export path.

        The single ``bevformer`` component carries the whole manual-MMP model
        (int8 base with sensitivity-selected int16 and fp16 tensors, baked into
        the published AIMET encodings). Report it as ``w8a16_mixed_fp16``: it has
        quantized activations + float, satisfies the collection's
        ``mixed_with_float`` declaration, and keeps the compile options identical
        to the prior ``w8a16`` export (both add ``--quantize_io``), so on-device
        latency is unchanged.
        """
        assert component_name in self.component_names
        return Precision.w8a16_mixed_fp16

    def get_evaluator(self) -> BaseEvaluator:
        return _make_bevformer_evaluator()

    @classmethod
    def get_eval_dataset_classes(cls) -> list:
        # Lazy: the dataset pulls in nuscenes-devkit + mmcv, which the demo/export
        # paths that import model.py don't need. Not a circular import.
        from qai_hub_models.models.bevformer.dataset import NuscenesBEVFormerDataset

        return [NuscenesBEVFormerDataset]
