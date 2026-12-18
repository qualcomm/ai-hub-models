# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from typing import cast

import numpy as np
import torch
from diffusers import DDPMScheduler
from qai_hub.public_rest_api import DatasetEntries

from qai_hub_models.models.dexgrasp_anything.constants import (
    D_X,
    NUM_COND_POINTS,
    NUM_DIFFUSION_STEPS,
    NUM_TRANSLATION_DIMS,
)
from qai_hub_models.models.dexgrasp_anything.dataset import (
    RealDexDataset,
    denormalize_qpos,
    split_pos_feat,
)
from qai_hub_models.models.dexgrasp_anything.model import DexGraspAnything as Model
from qai_hub_models.models.dexgrasp_anything.model import (
    build_ddpm_scheduler,
    make_generator,
    scene_encoder_args,
)
from qai_hub_models.models.protocols import ExecutableModelProtocol
from qai_hub_models.utils.base_app import (
    CollectionAppEvaluateProtocol,
    CollectionAppQuantizeProtocol,
    CollectionModelEvalGenerator,
)
from qai_hub_models.utils.base_dataset import DatasetSplit
from qai_hub_models.utils.inference import (
    AsyncInferenceJobModel,
    AsyncInferenceJobResult,
)
from qai_hub_models.utils.input_spec import InputSpec

DEFAULT_SCENE_ENCODER_CALIBRATION_SAMPLES = 64
DEFAULT_EPS_DENOISER_CALIBRATION_SAMPLES = 512
EPS_DENOISER_CALIBRATION_OBJECTS = 32
CALIBRATION_SEED = 0
# Fixed so float-vs-quantized eval comparisons differ because of the model,
# not because each run drew different DDPM sampling noise.
EVAL_SEED = 0

# A single pipeline component or a device-compiled stand-in for one.
_Component = ExecutableModelProtocol | AsyncInferenceJobModel
# What a component call returns: local tensor(s), or a pending device job.
_StepResult = torch.Tensor | tuple[torch.Tensor, ...] | AsyncInferenceJobResult

# Indices (within qpos's 24 ShadowHand joint angles, see dataset.py) of each
# finger's flexion joints -- excludes the
# wrist (0:2) and each finger's spread/rotation joint, so the reported
# "% curled" reflects how closed the finger is, not how splayed it is. Thumb
# uses THJ4/THJ1 (20, 23) only -- THJ3/THJ2 (21, 22) have symmetric ranges,
# not a 0=straight baseline.
_FINGER_FLEX_JOINT_INDICES = {
    "index finger": (3, 4, 5),
    "middle finger": (7, 8, 9),
    "ring finger": (11, 12, 13),
    "little finger": (16, 17, 18),
    "thumb": (20, 23),
}


def format_grasp_pose(object_name: str, grasp_pose: torch.Tensor) -> str:
    """
    Formats a normalized (pre-denormalize_qpos) grasp qpos as readable text:
    hand position in cm and each finger's curl as a percentage of its
    flexion range (0% = straight, 100% = fully curled).
    """
    grasp_pose = grasp_pose.squeeze(0)
    trans_cm = (denormalize_qpos(grasp_pose)[:NUM_TRANSLATION_DIMS] * 100.0).tolist()
    lines = [f'Grasp for "{object_name}":']
    lines.append(
        f"  hand position : x={trans_cm[0]:.1f} cm, y={trans_cm[1]:.1f} cm, "
        f"z={trans_cm[2]:.1f} cm"
    )
    for finger, indices in _FINGER_FLEX_JOINT_INDICES.items():
        curl_pct = (
            (
                (grasp_pose[[NUM_TRANSLATION_DIMS + i for i in indices]].mean() + 1.0)
                / 2.0
                * 100.0
            )
            .clamp(0.0, 100.0)
            .item()
        )
        lines.append(f"  {finger:<13}: {curl_pct:.0f}% curled")
    return "\n".join(lines)


def _check_cond_point_count(n_pos: int, n_feat: int) -> None:
    if n_pos != NUM_COND_POINTS or n_feat != NUM_COND_POINTS:
        raise ValueError(
            f"pos/feat must have exactly {NUM_COND_POINTS} points -- "
            f"DexGraspSceneEncoder.forward() hard-codes that point count "
            f"regardless of the input point count (got pos={n_pos}, feat={n_feat})."
        )


def encode_scene_cond(
    encoder: _Component,
    pos: torch.Tensor,
    feat: torch.Tensor,
) -> torch.Tensor | AsyncInferenceJobResult:
    """Host or device: captures `encoder`'s FPS topology, then calls it with it."""
    _check_cond_point_count(pos.shape[0], feat.shape[0])
    return encoder(*scene_encoder_args(pos, feat))


def _call_batched(
    component: _Component, per_object_args: Sequence[tuple[torch.Tensor, ...]]
) -> tuple[torch.Tensor, ...] | AsyncInferenceJobResult:
    """
    Calls `component` once per object in `per_object_args`. On device, all
    objects go in one multi-entry Hub job instead of one job per object.
    """
    if isinstance(component, AsyncInferenceJobModel):
        return component(*[list(arg) for arg in zip(*per_object_args, strict=True)])
    return (
        torch.cat(
            [cast(torch.Tensor, component(*args)) for args in per_object_args], dim=0
        ),
    )


def _ddpm_step(
    scheduler: DDPMScheduler,
    x_t: torch.Tensor,
    t: int,
    eps: torch.Tensor,
    generators: Sequence[torch.Generator | None],
) -> torch.Tensor:
    """
    Advances x_t -> x_{t-1} for one DDPM timestep, one sample at a time since
    each sample may carry its own generator (`run_model_for_eval`'s per-object
    noise streams). Shared by calibration, predict, and eval so their sampling
    can't drift apart.
    """
    return torch.cat(
        [
            scheduler.step(  # type: ignore[attr-defined]
                eps[b : b + 1], t, x_t[b : b + 1], generator=g
            ).prev_sample
            for b, g in enumerate(generators)
        ],
        dim=0,
    )


def _resolve(value: _StepResult) -> torch.Tensor:
    resolved: torch.Tensor | tuple[torch.Tensor, ...] = (
        value.wait() if isinstance(value, AsyncInferenceJobResult) else value
    )
    return resolved[0] if isinstance(resolved, tuple) else resolved


def _initial_noise(generators: Sequence[torch.Generator | None]) -> torch.Tensor:
    """Draws the starting x_T, one row per generator."""
    return torch.cat([torch.randn(1, D_X, generator=g) for g in generators], dim=0)


def _reverse_diffusion(
    scheduler: DDPMScheduler,
    x_t: torch.Tensor,
    cond: torch.Tensor,
    denoise: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], _StepResult],
    generators: Sequence[torch.Generator | None],
) -> Generator[tuple[torch.Tensor, ...] | AsyncInferenceJobResult, None, torch.Tensor]:
    """
    Runs the DDPM reverse process from x_T, the one loop shared by calibration,
    predict, and eval.

    Parameters
    ----------
    scheduler
        DDPM posterior schedule from `build_ddpm_scheduler()`.
    x_t
        Starting noise, shape (B, D_X).
    cond
        Scene conditioning embedding, one row per sample.
    denoise
        Predicts eps for `(x_t, ts, cond)`.
    generators
        One noise generator per sample, used by the scheduler's variance noise.

    Yields
    ------
    eps_result : tuple[torch.Tensor, ...] | AsyncInferenceJobResult
        Each step's eps prediction (possibly still pending on device), yielded
        before it is applied.

    Returns
    -------
    x_0 : torch.Tensor
        The final grasp pose after the last step.
    """
    for t in range(NUM_DIFFUSION_STEPS - 1, -1, -1):
        ts = torch.full((1,), t, dtype=torch.int32)
        eps_result = denoise(x_t, ts, cond)
        yield (
            eps_result
            if isinstance(eps_result, (tuple, AsyncInferenceJobResult))
            else (eps_result,)
        )
        x_t = _ddpm_step(scheduler, x_t, t, _resolve(eps_result), generators)
    return x_t


def _run_to_completion(
    steps: Generator[
        tuple[torch.Tensor, ...] | AsyncInferenceJobResult, None, torch.Tensor
    ],
) -> torch.Tensor:
    """Drives a `_reverse_diffusion` generator for callers that ignore its per-step results."""
    try:
        while True:
            next(steps)
    except StopIteration as done:
        return cast(torch.Tensor, done.value)


class DexGraspAnythingApp(CollectionAppEvaluateProtocol, CollectionAppQuantizeProtocol):
    """
    End-to-end DDPM ancestral sampling for DexGrasp-Anything: encodes the
    object once via `scene_encoder`, then samples against `eps_denoiser`.
    """

    def __init__(
        self,
        scene_encoder: _Component,
        eps_denoiser: _Component,
    ) -> None:
        self.scene_encoder = scene_encoder
        self.eps_denoiser = eps_denoiser
        self._schedule = build_ddpm_scheduler()
        # Running count of samples seeded so far across all `run_model_for_eval`
        # calls on this instance -- see its use there for why. Call
        # `reset_eval_state()` before reusing this app for a second eval pass,
        # or sample 0 of that pass will be seeded like a later sample instead
        # of EVAL_SEED.
        self._eval_sample_offset = 0

    @classmethod
    def from_pretrained(cls, model: Model) -> DexGraspAnythingApp:
        return cls(model.scene_encoder, model.eps_denoiser)

    def reset_eval_state(self) -> None:
        """Resets per-sample eval seeding; call before reusing this app for another `run_model_for_eval` pass."""
        self._eval_sample_offset = 0

    @classmethod
    def get_calibration_data(
        cls,
        collection_model: Model,
        component_name: str,
        input_specs: dict[str, InputSpec] | None = None,
        num_samples: int | None = None,
    ) -> DatasetEntries:
        """
        Calibration data from the RealDex train split: `scene_encoder` gets
        real point clouds; `eps_denoiser` gets (x_t, ts, cond) from float runs.

        Parameters
        ----------
        collection_model
            The DexGraspAnything collection model.
        component_name
            "scene_encoder" or "eps_denoiser".
        input_specs
            Unused; both components have fixed input shapes.
        num_samples
            Number of calibration samples to return.

        Returns
        -------
        calibration_data : DatasetEntries
            Per-input lists of numpy arrays in each component's input-spec shape.
        """
        dataset = RealDexDataset(split=DatasetSplit.TRAIN)
        rng = np.random.default_rng(CALIBRATION_SEED)
        encoder = collection_model.scene_encoder

        def scene(index: int) -> tuple[torch.Tensor, torch.Tensor]:
            pos_feat, _ = dataset[int(index)]
            return split_pos_feat(pos_feat)

        if component_name == "scene_encoder":
            n = num_samples or DEFAULT_SCENE_ENCODER_CALIBRATION_SAMPLES
            n = min(n, len(dataset))
            input_keys = list(encoder.get_input_spec())
            entries: DatasetEntries = {k: [] for k in input_keys}
            with torch.no_grad():
                for index in rng.choice(len(dataset), n, replace=False):
                    for k, v in zip(
                        input_keys, scene_encoder_args(*scene(index)), strict=True
                    ):
                        entries[k].append(v.numpy())
            return entries

        if component_name != "eps_denoiser":
            raise ValueError(f"Unknown component: {component_name}")

        schedule = build_ddpm_scheduler()
        generator = make_generator(CALIBRATION_SEED)
        n = num_samples or DEFAULT_EPS_DENOISER_CALIBRATION_SAMPLES
        num_objects = min(EPS_DENOISER_CALIBRATION_OBJECTS, n, len(dataset))
        steps: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        def record_and_denoise(
            x_t: torch.Tensor, ts: torch.Tensor, cond: torch.Tensor
        ) -> torch.Tensor:
            steps.append((x_t, ts, cond))
            return collection_model.eps_denoiser(x_t, ts, cond)

        with torch.no_grad():
            for index in rng.choice(len(dataset), num_objects, replace=False):
                pos, feat = scene(index)
                cond = cast(torch.Tensor, encode_scene_cond(encoder, pos, feat))
                _run_to_completion(
                    _reverse_diffusion(
                        schedule,
                        _initial_noise([generator]),
                        cond,
                        record_and_denoise,
                        [generator],
                    )
                )

        n = min(n, len(steps))
        chosen = [steps[i] for i in rng.choice(len(steps), n, replace=False)]
        return {
            name: [step[i].numpy() for step in chosen]
            for i, name in enumerate(("x_t", "ts", "cond"))
        }

    @classmethod
    def from_components(
        cls,
        models: list[ExecutableModelProtocol] | list[AsyncInferenceJobModel],
    ) -> DexGraspAnythingApp:
        """
        Parameters
        ----------
        models
            List of two components: [scene_encoder, eps_denoiser].

        Returns
        -------
        app : DexGraspAnythingApp
            App initialized with the provided components.
        """
        return cls(scene_encoder=models[0], eps_denoiser=models[1])

    def _denoise_batch(
        self, x_t: torch.Tensor, ts: torch.Tensor, cond: torch.Tensor
    ) -> tuple[torch.Tensor, ...] | AsyncInferenceJobResult:
        """One whole-batch `eps_denoiser` call (a single multi-entry Hub job on device)."""
        return _call_batched(
            self.eps_denoiser,
            [(x_t[b : b + 1], ts, cond[b : b + 1]) for b in range(x_t.shape[0])],
        )

    def predict(
        self,
        pos: torch.Tensor,
        feat: torch.Tensor,
        seed: int | None = None,
    ) -> torch.Tensor:
        """
        Generates one grasp pose sample conditioned on an object point cloud.

        Parameters
        ----------
        pos
            Point xyz positions, shape (NUM_COND_POINTS, 3), float32.
        feat
            Point surface normals, shape (NUM_COND_POINTS, 3), float32.
        seed
            Optional seed for the initial noise draw, for deterministic output.

        Returns
        -------
        x_t : torch.Tensor
            Generated grasp pose parameters, shape (1, D_X), float32,
            normalized to [-1, 1]. Not physics-refined; call
            `qai_hub_models.models.dexgrasp_anything.dataset.denormalize_qpos()`
            to convert to metres and radians.
        """
        generator = make_generator(seed)
        cond = _resolve(encode_scene_cond(self.scene_encoder, pos, feat))
        return _run_to_completion(
            _reverse_diffusion(
                self._schedule,
                _initial_noise([generator]),
                cond,
                self.eps_denoiser,
                [generator],
            )
        )

    def run_model_for_eval(
        self,
        model_input: Generator[AsyncInferenceJobResult] | tuple[torch.Tensor, ...],
        model_batch_size: int,
    ) -> CollectionModelEvalGenerator:
        """
        Pipeline: one whole-batch `scene_encoder` job, then
        `NUM_DIFFUSION_STEPS` sequential whole-batch `eps_denoiser` jobs.
        """
        if isinstance(model_input, tuple):
            pos_feat = model_input[0]
        else:
            pos_feat = torch.cat(
                cast("tuple[torch.Tensor, ...]", next(model_input)), dim=0
            )

        batch_size = pos_feat.shape[0]
        pos, feat = split_pos_feat(pos_feat)
        _check_cond_point_count(pos.shape[1], feat.shape[1])

        scene_args = [scene_encoder_args(pos[b], feat[b]) for b in range(batch_size)]
        cond_result = _call_batched(self.scene_encoder, scene_args)
        yield cond_result
        cond = _resolve(cond_result)

        # Per-sample generators, seeded by running sample index rather than
        # local batch position b: if model_batch_size ever splits one job's
        # samples across multiple run_model_for_eval calls, seeding by b alone
        # would repeat the same noise at the same position in every call (e.g.
        # objects 0 and model_batch_size would always draw identically).
        generators = [
            make_generator(EVAL_SEED + self._eval_sample_offset + b)
            for b in range(batch_size)
        ]
        self._eval_sample_offset += batch_size

        x_t = yield from _reverse_diffusion(
            self._schedule,
            _initial_noise(generators),
            cond,
            self._denoise_batch,
            generators,
        )
        return (x_t,)
