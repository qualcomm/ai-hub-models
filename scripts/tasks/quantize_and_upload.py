# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

import os
import shlex
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path

from .github import append_to_summary
from .task import (
    CompositeTask,
    RunCommandsTask,
    RunCommandsWithVenvTask,
    Task,
)
from .util import check_manifest_field, get_release_manifest_str_field

# (task, num_samples, metric line prefix) run on both the quantized checkpoint and
# the unquantized model; 0 runs the whole split.
EVAL_TASKS = (("wikitext", 0, "PPL"), ("mmlu", 1000, "MMLU:"))
FAILURE_LOG_TAIL_LINES = 40

# Profile ci-setup writes when given aws-role-arn.
AWS_PROFILE = "qaihm"
PRIVATE_BUCKET = "qai-hub-models-private-assets"
EPHEMERAL_QUANTIZE_ASSETS_PREFIX = "ephemeral_quantize_assets/gh_actions"
# Where a validated checkpoint is published; mirrors asset_bases.yaml's
# model_asset_folder.
PUBLIC_BUCKET = "qaihub-public-assets"
PUBLIC_MODEL_PREFIX = "qai-hub-models/models"

# The one file a restricted model publishes: its encodings are our own work, while
# the exported graph and weights are the model itself and stay private.
ENCODINGS_FILENAME = "model.encodings"
# evaluate writes its logs into the checkpoint dir; they are reported in the run
# summary and are not part of the checkpoint.
ARCHIVE_EXCLUDE_GLOBS = ("eval_*.log",)


def format_eval_logs(checkpoint_dir: Path) -> str:
    """Task x checkpoint table of each eval log's metric line, else its last line."""
    if not any(checkpoint_dir.glob("eval_*.log")):
        return ""
    rows = ["| Task | Quantized | Unquantized |", "|---|---|---|"]
    for task, _, metric_prefix in EVAL_TASKS:
        cells = []
        for label in ("quantized", "unquantized"):
            log_path = checkpoint_dir / f"eval_{label}_{task}.log"
            text = (
                log_path.read_text(encoding="utf-8", errors="replace")
                if log_path.exists()
                else ""
            )
            lines = [x.strip() for x in reversed(text.splitlines()) if x.strip()]
            # Last line is the error when eval failed.
            last = next(
                (x for x in lines if x.startswith(metric_prefix)),
                lines[0] if lines else "",
            )
            # A | in an error message would split the cell.
            cells.append(
                f"`{last.replace('|', chr(92) + '|')}`" if last else "(no output)"
            )
        rows.append(f"| {task} | {' | '.join(cells)} |")
    return "\n".join(rows)


def archive_checkpoint(checkpoint_dir: Path, zip_path: Path) -> None:
    """Zip *checkpoint_dir*, leaving out files matching ARCHIVE_EXCLUDE_GLOBS."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(checkpoint_dir.rglob("*")):
            if not path.is_file():
                continue
            if any(path.match(pattern) for pattern in ARCHIVE_EXCLUDE_GLOBS):
                continue
            archive.write(path, path.relative_to(checkpoint_dir).as_posix())


def public_upload_cmd(source: str, model_id: str, name: str) -> str:
    """``aws s3 cp`` of *source* to ``v<N>/<name>`` in the public asset store."""
    dest = f"s3://{PUBLIC_BUCKET}/{PUBLIC_MODEL_PREFIX}/{model_id}/v<N>/{name}"
    return (
        f"aws s3 cp \\\n  {source} \\\n  {dest} \\\n"
        f"  --acl public-read --profile {AWS_PROFILE}"
    )


def build_upload_report(
    model_id: str,
    precision: str,
    s3_key: str,
    eval_logs: str,
    restrict_model_sharing: str | None,
    local_commands: list[str],
) -> str:
    """Markdown report for the run summary: where the zip is and how to use it.

    ``restrict_model_sharing`` is the model's license when its manifest forbids sharing
    weights, else None.
    """
    s3_url = f"s3://{PRIVATE_BUCKET}/{s3_key}"
    sections = [f"## Quantized `{model_id}` {precision}"]
    if eval_logs:
        sections.append(f"### Evaluation\n\n{eval_logs}")
    sections.append(
        "### Reproduce locally\n\n```bash\n" + "\n".join(local_commands) + "\n```"
    )
    sections.append(f"### Asset\n\n```\n{s3_url}\n```")
    sections.append(
        "### Run scorecard on it\n\nDispatch the scorecard workflow with "
        f"`models` = `{model_id}` and `options` = (paste exactly, the bucket name "
        f"is not part of it):\n\n```\ncheckpoint={s3_key}\n```"
    )
    if not restrict_model_sharing:
        sections.append(
            "### Publish it\n\nOnce the scorecard looks good, copy the zip to the "
            "public asset store. `<N>` is a new, empty version folder; bump "
            f"`MODEL_ASSET_VERSION` in `{model_id}/model.py` to match. `<name>` is "
            "that precision's value in the model's `DEFAULT_CHECKPOINT`, since "
            "that is what the loader looks for. It is not the zip's own name "
            f"(`{Path(s3_key).name}`) and differs per model, so read it from "
            "`model.py`.\n\n```bash\n"
            f"{public_upload_cmd(s3_url, model_id, '<name>.zip')}"
            "\n```\n\n"
            "See "
            "https://github.com/qualcomm/ai-hub-models/blob/main/CONTRIBUTING.md#uploading-assets-to-s3"
            " for AWS auth and versioning."
        )
    else:
        sections.append(
            f"### :warning: Sharing restricted\n\n`{model_id}` restricts model "
            f"sharing (license: `{restrict_model_sharing}`), so only the "
            "encodings were uploaded, not the weights. A consumer re-exports the "
            "ONNX from the source weights under its own license acceptance.\n\n"
            "To publish, copy the encodings. `<N>` is a new, empty version "
            "folder (bump "
            f"`MODEL_ASSET_VERSION` in `{model_id}/model.py` to match) and `<name>` "
            "is that precision's value in `DEFAULT_CHECKPOINT`.\n\n```bash\n"
            f"{public_upload_cmd(s3_url, model_id, '<name>/model.encodings')}\n```"
        )
    return "\n\n".join(sections)


class FunctionTask(Task):
    """A Task that runs a python callable."""

    def __init__(self, group_name: str, fn: Callable[[], None]) -> None:
        super().__init__(group_name)
        self.fn = fn

    def does_work(self) -> bool:
        return True

    def run_task(self) -> bool:
        self.fn()
        return True


class QuantizeAndUploadTask(CompositeTask):
    """
    Quantize a model, evaluate the checkpoint and upload it to S3.

    Configured by the quantize_and_upload workflow's QAIHM_QUANTIZE_* env vars:
    MODEL_ID, PRECISION, ARGS, EVALUATE and CHECKPOINT_DIR, plus
    QAIHM_UNQUANTIZED_CHECKPOINT. Evaluation never fails the task: the checkpoint is the
    deliverable, and quantizing it may have taken many hours.

    ``stage`` runs only the steps before the upload ("quantize") or the upload and its
    report ("upload"); the default ("all") runs both.
    """

    def __init__(self, venv: str | None, stage: str = "all") -> None:
        if stage not in ("all", "quantize", "upload"):
            raise ValueError(f"Unknown stage {stage!r}")
        model_id = os.environ["QAIHM_QUANTIZE_MODEL_ID"]
        precision = os.environ["QAIHM_QUANTIZE_PRECISION"]
        unquantized_checkpoint = os.environ["QAIHM_UNQUANTIZED_CHECKPOINT"]
        out_dir = os.environ["QAIHM_QUANTIZE_CHECKPOINT_DIR"]
        # shlex.quote keeps every value inert: none of them is parsed as shell.
        q = shlex.quote
        extra_args = shlex.join(shlex.split(os.environ.get("QAIHM_QUANTIZE_ARGS", "")))

        self.quantize_log = os.path.join(
            os.environ.get("RUNNER_TEMP", tempfile.gettempdir()), "quantize.log"
        )
        self.model_id = model_id
        self.precision = precision

        def quantize_cmd(output_dir: str) -> str:
            return (
                f"python -m qai_hub_models.models.{model_id}.quantize "
                f"--precision {q(precision)} --checkpoint {q(unquantized_checkpoint)} "
                f"-o {q(output_dir)} {extra_args}"
            ).rstrip()

        def evaluate_cmd(checkpoint: str, task: str, num_samples: int) -> str:
            return (
                f"qai-hub-models evaluate {q(model_id)} --checkpoint {q(checkpoint)} "
                f"--task {q(task)} --num-samples {num_samples}"
            )

        def evaluate(checkpoint: str, label: str, task: str, num_samples: int) -> Task:
            # No pipefail: a failed metric is ignored, and the log it wrote is
            # what the upload report reads.
            return RunCommandsWithVenvTask(
                group_name=f"Evaluate {label} ({task})",
                venv=venv,
                commands=f"{evaluate_cmd(checkpoint, task, num_samples)} 2>&1 "
                f"| tee {q(os.path.join(out_dir, f'eval_{label}_{task}.log'))}",
                raise_on_failure=False,
            )

        # The summary's copy of the commands, with a local output dir in place of
        # the runner's.
        local_out = "./quantized_checkpoint"
        local_commands = [
            f"qai-hub-models install {q(model_id)}",
            quantize_cmd(local_out),
        ]

        tasks: list[Task] = [
            RunCommandsWithVenvTask(
                "Install model dependencies",
                venv,
                f"qai-hub-models install {q(model_id)} --yes",
            ),
            # pipefail so tee does not mask a failed quantize; the log feeds the
            # failure summary.
            RunCommandsWithVenvTask(
                "Quantize",
                venv,
                f"set -o pipefail && {quantize_cmd(out_dir)} 2>&1 "
                f"| tee {q(self.quantize_log)}",
            ),
        ]
        if os.environ.get("QAIHM_QUANTIZE_EVALUATE", "").lower() == "true":
            local_commands += [
                evaluate_cmd(checkpoint, task, num_samples)
                for checkpoint in (local_out, unquantized_checkpoint)
                for task, num_samples, _ in EVAL_TASKS
            ]
            # Quantized first: if the baseline dies, the numbers that matter survive.
            tasks.append(
                CompositeTask(
                    "Evaluate checkpoint",
                    [
                        evaluate(checkpoint, label, task, num_samples)
                        for checkpoint, label in (
                            (out_dir, "quantized"),
                            (unquantized_checkpoint, "unquantized"),
                        )
                        for task, num_samples, _ in EVAL_TASKS
                    ],
                    continue_after_single_task_failure=True,
                    raise_on_failure=False,
                )
            )
        # Namespaces the upload so two people quantizing the same model and
        # precision cannot overwrite each other.
        run_id = os.environ["GITHUB_RUN_ID"]
        checkpoint_dir = Path(out_dir)
        # The license when the manifest forbids redistributing weights, else None.
        restrict_model_sharing = (
            get_release_manifest_str_field(model_id, "license_type") or "unspecified"
            if check_manifest_field(model_id, "restrict_model_sharing")
            else None
        )
        # A restricted model uploads only its encodings, never the weights.
        if restrict_model_sharing:
            upload_path = checkpoint_dir / ENCODINGS_FILENAME
        else:
            upload_path = checkpoint_dir.parent / f"{model_id}-{precision}.zip"
        s3_key = f"{EPHEMERAL_QUANTIZE_ASSETS_PREFIX}/{run_id}/{upload_path.name}"

        def package() -> None:
            if not restrict_model_sharing:
                archive_checkpoint(checkpoint_dir, upload_path)

        def report() -> None:
            append_to_summary(
                build_upload_report(
                    model_id,
                    precision,
                    s3_key,
                    format_eval_logs(checkpoint_dir),
                    restrict_model_sharing,
                    local_commands,
                )
            )

        upload = RunCommandsTask(
            "Upload to S3",
            f"aws s3 cp {q(str(upload_path))} {q(f's3://{PRIVATE_BUCKET}/{s3_key}')} "
            f"--profile {AWS_PROFILE}",
        )
        tasks += [
            FunctionTask("Package checkpoint", package),
            upload,
            FunctionTask("Write upload report", report),
        ]
        # The workflow runs the upload as its own step so it can take fresh AWS
        # credentials: quantizing can outlast CI Setup's 12-hour session.
        if stage == "quantize":
            tasks = tasks[: tasks.index(upload)]
        elif stage == "upload":
            tasks = tasks[tasks.index(upload) :]
        super().__init__("Quantize and upload", tasks)

    def run_task(self) -> bool:
        result = super().run_task()
        if not result:
            self._write_failure_summary()
        return result

    def _write_failure_summary(self) -> None:
        # The report step only runs on success; without this a failed run's page
        # is empty.
        failed = next((t.group_name for t in self.tasks if t.last_result is False), "")
        lines = [
            f"## Quantizing `{self.model_id}` {self.precision} failed",
            "",
            f"Failed at **{failed}**. Nothing was uploaded to S3.",
            "",
        ]
        try:
            tail = Path(self.quantize_log).read_text().splitlines()
        except OSError:
            tail = []
        if tail:
            lines += [
                f"<details><summary>Last {FAILURE_LOG_TAIL_LINES} lines</summary>",
                "",
                "```",
                *tail[-FAILURE_LOG_TAIL_LINES:],
                "```",
                "</details>",
            ]
        else:
            lines.append("No output was captured; see the step log above.")
        append_to_summary("\n".join(lines))
