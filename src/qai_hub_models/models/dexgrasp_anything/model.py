# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Any, cast

import torch
from diffusers import DDPMScheduler
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from qai_hub.client import Device
from typing_extensions import Self

from qai_hub_models import Precision, SampleInputsType, TargetRuntime
from qai_hub_models.models.dexgrasp_anything.constants import (
    D_X,
    NUM_COND_POINTS,
    NUM_DIFFUSION_STEPS,
)
from qai_hub_models.models.dexgrasp_anything.dataset import (
    RealDexDataset,
    split_pos_feat,
)
from qai_hub_models.models.dexgrasp_anything.evaluator import (
    GraspPoseMeanAbsoluteErrorEvaluator,
)
from qai_hub_models.models.dexgrasp_anything.external_repos.dexgrasp_anything.models.model.pointtransformer import (
    PointTransformerEnc,
)
from qai_hub_models.models.dexgrasp_anything.external_repos.dexgrasp_anything.models.model.unet import (
    UNetModel,
)
from qai_hub_models.models.dexgrasp_anything.model_patches import (
    compute_fps_topology,
    fps_stage_sizes,
    make_topology_aware,
    replay_topology,
)
from qai_hub_models.models.templates.optimizations.group_norm import (
    decompose_group_norms,
)
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset, load_numpy
from qai_hub_models.utils.base_collection_model import WorkbenchModelCollection
from qai_hub_models.utils.base_dataset import BaseDataset
from qai_hub_models.utils.base_evaluator import BaseEvaluator
from qai_hub_models.utils.base_model import BaseModel
from qai_hub_models.utils.input_spec import InputSpec, IoType, OutputSpec, TensorSpec

MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 1

# Third-party checkpoint hosted on HF Hub, not Qualcomm's own asset store.
WEIGHTS_REPO_ID = "GaussionZhong/Dexgraspanyting"
WEIGHTS_REVISION = "b24637ce366af4dd75cff723d2b853179155ec29"
WEIGHTS_FILENAME = "Realdex.pth"
WEIGHTS_STATE_DICT_PREFIX = "module.eps_model."

# Requested per component; lowered automatically on devices with fewer cores.
NUM_HTP_CORES = 4
SAMPLE_INPUTS_SEED = 0
# Point count after each of the scene encoder's 4 FPS downsample stages
# (enc2-enc5), e.g. (512, 128, 32, 8) for NUM_COND_POINTS == 2048.
FPS_STAGE_SIZES = fps_stage_sizes(NUM_COND_POINTS)

# Representative scene-encoder (pos, feat) input: one RealDex object's raw point
# cloud. This is raw, unmodified data (no model was run to produce it), so it's
# hosted on the public asset store.
SCENE_ENCODER_SAMPLE_POS_FEAT = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "scene_encoder_sample_pos_feat.npy"
)

# Scene conditioning embedding for SCENE_ENCODER_SAMPLE_POS_FEAT, precomputed
# since it's a model output (not raw data): `DexGraspEpsDenoiser._sample_inputs_impl`
# below loads it directly instead of running the scene encoder at sample-input time.
SAMPLE_COND = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "sample_cond.npy"
)

# Mirrors configs/model/unet_grasp.yaml at the pinned commit
# (86353d710ca71d0f547f0d8b15cc8ca959c78163).
UNET_CFG = OmegaConf.create(
    {
        "d_x": D_X,
        "d_model": 512,
        "time_embed_mult": 2,
        "nblocks": 4,
        "transformer_depth": 1,
        "resblock_dropout": 0.0,
        "transformer_num_heads": 8,
        "transformer_dim_head": 64,
        "transformer_dropout": 0.1,
        "transformer_mult_ff": 2,
        "context_dim": 512,
        "use_position_embedding": False,
        "scene_model": {
            "name": "PointTransformer",
            "use_color": False,
            "use_normal": True,
            "num_points": NUM_COND_POINTS,
            "pretrained_weights": None,
            "pretrained_weights_slurm": None,
        },
        "freeze_scene_model": False,
        "use_llm": False,
    }
)


def _offset_tensor(pos: torch.Tensor) -> torch.Tensor:
    """Pointops' point-count offset for a single-cloud (no-batching) call, shared by every scene-encoder caller."""
    return torch.tensor([pos.shape[0]], dtype=torch.int32, device=pos.device)


def scene_encoder_args(
    pos: torch.Tensor, feat: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Offset -> compute_fps_topology -> (pos, feat, *fps_idx); shared by every scene-encoder caller."""
    return (pos, feat, *compute_fps_topology(pos, _offset_tensor(pos)))


def _load_unet_model() -> UNetModel:
    model = UNetModel(UNET_CFG, slurm=False)
    path = hf_hub_download(
        repo_id=WEIGHTS_REPO_ID, filename=WEIGHTS_FILENAME, revision=WEIGHTS_REVISION
    )
    state_dict = torch.load(path, map_location="cpu", weights_only=True)["model"]
    eps_state_dict = {
        k[len(WEIGHTS_STATE_DICT_PREFIX) :]: v
        for k, v in state_dict.items()
        if k.startswith(WEIGHTS_STATE_DICT_PREFIX)
    }
    model.load_state_dict(eps_state_dict, strict=True)
    decompose_group_norms(model)
    make_topology_aware(model.scene_model)
    return model


def _load_split() -> tuple[torch.nn.Module, UNetModel]:
    """Loads the checkpoint once and splits it into (scene_model, unet-without-scene_model)."""
    model = _load_unet_model()
    scene_model = model.scene_model
    del model.scene_model
    return scene_model, model


def build_ddpm_scheduler() -> DDPMScheduler:
    """
    DDPM posterior schedule (Ho et al. 2020) for reconstructing x_{t-1} from
    predicted noise, mirroring configs/diffuser/ddpm.yaml at the pinned
    commit (86353d710ca71d0f547f0d8b15cc8ca959c78163).
    """
    return DDPMScheduler(
        num_train_timesteps=NUM_DIFFUSION_STEPS,
        beta_start=1e-4,
        beta_end=1e-2,
        beta_schedule="linear",
        prediction_type="epsilon",
        variance_type="fixed_small",
        clip_sample=False,
    )


def make_generator(seed: int | None) -> torch.Generator | None:
    """Shared by sample-input generation, calibration, predict, and eval so their sampling noise can't drift apart."""
    return None if seed is None else torch.Generator(device="cpu").manual_seed(seed)


class _DexGraspComponent(BaseModel):
    """Base of both exported components; sets the QAIRT prepare options."""

    def get_hub_qairt_prepare_options(
        self, target_runtime: TargetRuntime, device: Device
    ) -> str:
        return f"--qnn_options default_graph_htp_num_cores={NUM_HTP_CORES}"


class DexGraspEpsDenoiser(_DexGraspComponent):
    """
    Eps-denoiser UNet from DexGrasp-Anything's conditional DDPM.

    Wraps the UNet blocks only; the PointTransformer scene encoder lives in
    `DexGraspSceneEncoder` and is never held here, since it runs once per
    object (not once per diffusion step) and has its own, unrelated
    export-time concerns.

    The exported graph returns epsilon only -- the DDPM posterior update
    (x_t -> x_{t-1}) is not traceable as a single static graph across all
    `NUM_DIFFUSION_STEPS` steps, so it runs host-side via a
    `diffusers.DDPMScheduler` (see `build_ddpm_scheduler()`) instead.
    """

    @classmethod
    def from_pretrained(cls) -> Self:
        _, unet = _load_split()
        return cls(unet)

    def forward(
        self, x_t: torch.Tensor, ts: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        """
        Predicts the diffusion noise for one reverse-diffusion step.

        Parameters
        ----------
        x_t
            Noisy grasp pose parameters, shape (1, 27), float32.
        ts
            Current diffusion timestep, shape (1,), int32.
        cond
            Scene conditioning embedding from `encode_scene_cond()`
            (`app.py`), shape (1, 8, 512), float32.

        Returns
        -------
        eps : torch.Tensor
            Predicted noise, shape (1, 27), float32.
        """
        return self.model(x_t, ts, cond)

    def get_input_spec(self) -> InputSpec:
        return {
            "x_t": TensorSpec(shape=(1, D_X), dtype="float32", io_type=IoType.TENSOR),
            "ts": TensorSpec(shape=(1,), dtype="int32", io_type=IoType.TENSOR),
            "cond": TensorSpec(
                shape=(1, FPS_STAGE_SIZES[-1], 512),
                dtype="float32",
                io_type=IoType.TENSOR,
            ),
        }

    def get_output_spec(self) -> OutputSpec:
        return {
            "eps": TensorSpec(),
        }

    def _sample_inputs_impl(
        self, input_spec: InputSpec | None = None, *args: Any, **kwargs: Any
    ) -> SampleInputsType:
        cond = torch.from_numpy(load_numpy(SAMPLE_COND))
        generator = make_generator(SAMPLE_INPUTS_SEED)
        x_t = torch.randn(1, D_X, generator=generator).numpy()
        ts = torch.tensor([NUM_DIFFUSION_STEPS - 1], dtype=torch.int32).numpy()
        return {"x_t": [x_t], "ts": [ts], "cond": [cond.numpy()]}


class DexGraspSceneEncoder(_DexGraspComponent):
    """
    PointTransformer scene encoder from DexGrasp-Anything's conditional DDPM.

    The encoder's furthest-point-sampling (FPS) downsample indices are
    computed from point coordinates via a sequential per-point recurrence
    that a tracer cannot export. `encode_scene_cond()` (`app.py`) computes
    those indices host-side once per object and feeds them into `forward()`
    as plain tensor inputs. KNN neighbor search, by contrast, has `.item()`
    calls and `if` branches that only trace safely because this model's
    point count is fixed at `NUM_COND_POINTS`, so `forward()` computes it
    live.

    Host-only helpers that build the inputs `forward()` expects (FPS
    topology capture, end-to-end encode) live in `DexGraspAnythingApp`
    (`app.py`), not here -- this class holds only what gets exported.
    """

    @classmethod
    def from_pretrained(cls) -> Self:
        scene_model, _ = _load_split()
        return cls(scene_model)

    def forward(
        self,
        pos: torch.Tensor,
        feat: torch.Tensor,
        fps_idx_2: torch.Tensor,
        fps_idx_3: torch.Tensor,
        fps_idx_4: torch.Tensor,
        fps_idx_5: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encodes a single object's point cloud into the scene conditioning
        embedding, given precomputed FPS downsample indices from
        `encode_scene_cond()` (`app.py`). KNN neighbor search is computed
        live from `pos` indexed by these FPS indices.

        Parameters
        ----------
        pos
            Point xyz positions, shape (NUM_COND_POINTS, 3), float32.
        feat
            Point surface normals, shape (NUM_COND_POINTS, 3), float32.
        fps_idx_2
            Furthest-point-sampling indices for encoder stage 2, shape (512,), int32.
        fps_idx_3
            Furthest-point-sampling indices for encoder stage 3, shape (128,), int32.
        fps_idx_4
            Furthest-point-sampling indices for encoder stage 4, shape (32,), int32.
        fps_idx_5
            Furthest-point-sampling indices for encoder stage 5, shape (8,), int32.

        Returns
        -------
        cond : torch.Tensor
            Scene conditioning embedding, shape (1, 8, 512), float32.
        """
        model = cast(PointTransformerEnc, self.model)
        offset = _offset_tensor(pos)
        fps_idx = [fps_idx_2, fps_idx_3, fps_idx_4, fps_idx_5]
        with replay_topology(fps_idx):
            # pointops' CPU kernels assert contiguity; callers often pass column
            # slices of a stacked (pos, feat) tensor, which are non-contiguous.
            _, x5, _ = model((pos.contiguous(), feat.contiguous(), offset))
        return x5.unsqueeze(0)

    def _sample_inputs_impl(
        self, input_spec: InputSpec | None = None, *args: Any, **kwargs: Any
    ) -> SampleInputsType:
        # pos/feat must be a real object point cloud, not noise -- random points
        # have no coherent local neighborhoods, so FPS/KNN topology (and the
        # resulting numerics) wouldn't resemble what the model sees in practice.
        pos_feat = torch.from_numpy(load_numpy(SCENE_ENCODER_SAMPLE_POS_FEAT))
        pos, feat = split_pos_feat(pos_feat)
        names = self.get_input_spec().keys()
        sample = dict(zip(names, scene_encoder_args(pos, feat), strict=True))
        return {name: [tensor.numpy()] for name, tensor in sample.items()}

    def get_input_spec(self) -> InputSpec:
        return {
            "pos": TensorSpec(
                shape=(NUM_COND_POINTS, 3), dtype="float32", io_type=IoType.TENSOR
            ),
            "feat": TensorSpec(
                shape=(NUM_COND_POINTS, 3), dtype="float32", io_type=IoType.TENSOR
            ),
            **{
                f"fps_idx_{stage}": TensorSpec(
                    shape=(size,), dtype="int32", io_type=IoType.TENSOR
                )
                for stage, size in enumerate(FPS_STAGE_SIZES, start=2)
            },
        }

    def get_output_spec(self) -> OutputSpec:
        return {
            "cond": TensorSpec(),
        }

    def get_hub_compile_options(
        self,
        target_runtime: TargetRuntime,
        precision: Precision,
        other_compile_options: str = "",
        device: Device | None = None,
        context_graph_name: str | None = None,
    ) -> str:
        compile_options = super().get_hub_compile_options(
            target_runtime, precision, other_compile_options, device, context_graph_name
        )
        if target_runtime != TargetRuntime.ONNX:
            # FPS/KNN index computation produces int64 intermediates that
            # TFLite/QNN can't represent; this truncates them to int32.
            compile_options += " --truncate_64bit_tensors"
        return compile_options


class DexGraspAnything(WorkbenchModelCollection[BaseModel]):
    """
    DexGrasp-Anything's conditional DDPM, split into two separately-exportable
    components: `scene_encoder` (PointTransformer object encoder, run once
    per object) and `eps_denoiser` (UNet, run once per diffusion step).
    """

    def __init__(
        self, scene_encoder: DexGraspSceneEncoder, eps_denoiser: DexGraspEpsDenoiser
    ) -> None:
        super().__init__({"scene_encoder": scene_encoder, "eps_denoiser": eps_denoiser})
        # WorkbenchModelCollection.__init__ already does this via setattr; repeated
        # explicitly so mypy can see the attributes (see pyannote_speaker_diarization).
        self.scene_encoder = scene_encoder
        self.eps_denoiser = eps_denoiser

    @classmethod
    def from_pretrained(cls) -> Self:
        scene_model, unet = _load_split()
        return cls(DexGraspSceneEncoder(scene_model), DexGraspEpsDenoiser(unet))

    @classmethod
    def get_eval_dataset_classes(cls) -> list[type[BaseDataset]]:
        return [RealDexDataset]

    def get_evaluator(self) -> BaseEvaluator:
        return GraspPoseMeanAbsoluteErrorEvaluator()
