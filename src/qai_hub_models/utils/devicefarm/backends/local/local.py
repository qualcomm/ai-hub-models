# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Local-device implementation of the DeviceFarm contract.

Runs the same on-device workloads QDC and AWS Device Farm run -- bundles such
as Genie and GenieX-bench, with more bundle forms to come -- against hardware
you have in front of you, with this host standing in for the cloud test host
the device scripts expect.

adb is the Android transport and only the Android transport. That falls out of
how the bundles are built rather than being a choice made here: an Android
bundle ships a *host-side* pytest driver that shells out to adb, because a phone
cannot host the driver itself. The Linux and Windows bundles ship a
*device-side* script (``run_linux.sh`` remounts / and runs aarch64-oe binaries;
``run_windows.ps1`` runs genie-t2t-run.exe), so for those the submitting machine
IS the device and nothing is pushed anywhere.

Two shapes, picked from the bundle's ``entry_script`` the same way QDC picks its
test framework:

* No entry script (Android phone / QRD): the bundle's pytest suite runs on this
  host and drives the phone over adb, from a Linux or Windows host alike.
* An entry script (IoT Linux such as IQ9, or Snapdragon X / X2 Elite Windows):
  the bundle is staged into the script's own directory on this machine and the
  script runs here -- bash or PowerShell, no adb. Submit from the device itself;
  driving one remotely is QDC's job.

Unlike the cloud backends, ``submit_bundle`` blocks until the run is finished:
there is one device, so serializing is the only schedule that produces valid
numbers. The submit/collect split still works because every run's outputs land
in a run directory named by the job id, so ``collect`` can be a separate
process from ``submit``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import ntpath
import os
import platform
import posixpath
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock
from qai_hub_models_cli.common import LOCAL_STORE_DEFAULT_PATH

from qai_hub_models.utils.devicefarm.devicefarm import (
    DEFAULT_JOB_TIMEOUT,
    DeviceFarm,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Directory the Android and IoT-Linux device scripts write their outputs to.
# Mirrors QDC's automatic harvesting and AWS's post_test `adb pull`.
DEVICE_LOGS_DIR = "/data/local/tmp/device_logs"
# Candidate output directories per platform, tried in order. Windows has two
# because genie's run_windows.ps1 was renamed to device_logs while geniex's
# run_geniex_bench_windows.ps1 still writes the older QDC_Logs; collecting
# whichever appeared avoids depending on that being reconciled.
POSIX_DEVICE_LOGS_DIRS = (DEVICE_LOGS_DIR,)
WINDOWS_DEVICE_LOGS_DIRS = ("C:\\Temp\\device_logs", "C:\\Temp\\QDC_Logs")
# Name of the collected copy inside a run directory. Kept equal to the on-device
# basename so `adb pull <DEVICE_LOGS_DIR> <run_dir>` lands exactly here.
RUN_DEVICE_LOGS_SUBDIR = "device_logs"

SERIAL_ENVVAR = "QAIHM_LOCAL_DEVICE_SERIAL"
RUNS_DIR_ENVVAR = "QAIHM_LOCAL_RUNS_DIR"
WORKLOAD_PYTHON_ENVVAR = "QAIHM_LOCAL_WORKLOAD_PYTHON"

# Job ids are read back from a jobs_file (user-editable) and then joined into a
# filesystem path, so they are validated rather than trusted.
_JOB_ID_RE = re.compile(r"^local-[0-9]{8}T[0-9]{6}-[0-9a-f]{8}$")

# entry_script is a public submit_bundle parameter; _device_root_from_entry_script
# refuses to resolve one outside these roots before it's handed to rmtree.
# Windows comparison lowercases the candidate first, since Windows paths are
# case-insensitive.
_POSIX_DEVICE_ROOT_PREFIX = "/data/local/tmp/"
_WINDOWS_DEVICE_ROOT_PREFIX = "c:\\temp\\"

_STATUS_FILE = "status.json"
_HOST_LOG_FILE = "host.log"
_VENV_READY_FILE = ".requirements-installed"

_STATUS_COMPLETED = "COMPLETED"
_RESULT_PASSED = "PASSED"
_RESULT_FAILED = "FAILED"


@dataclass
class LocalLogFile:
    """Duck-types the ``.filename`` attribute QDC job-log objects expose."""

    filename: str


def _adb(serial: str | None, *args: str) -> list[str]:
    return ["adb", *(("-s", serial) if serial else ()), *args]


def list_attached_devices() -> list[str]:
    """Serials of every device ``adb`` currently reports as ready."""
    try:
        out = subprocess.run(
            ["adb", "devices"], capture_output=True, text=True, check=True
        ).stdout
    except FileNotFoundError as err:
        raise RuntimeError(
            "`adb` was not found on PATH; the local device-farm backend drives "
            "the attached device over adb. Install platform-tools and re-run."
        ) from err
    serials = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) == 2 and parts[1] == "device":
            serials.append(parts[0])
    return serials


def resolve_serial(serial: str | None = None) -> str:
    """The adb serial to run against: the explicit one, else the sole attachment."""
    if serial:
        return serial
    attached = list_attached_devices()
    if not attached:
        raise RuntimeError(
            "No adb device is attached (or all are unauthorized/offline). "
            "Check `adb devices`."
        )
    if len(attached) > 1:
        raise RuntimeError(
            f"{len(attached)} adb devices are attached ({', '.join(attached)}); "
            f"set {SERIAL_ENVVAR} to the one to run against."
        )
    return attached[0]


@dataclass
class LocalDeviceFarmConfig:
    runs_root: Path
    # None resolves to the sole attached device on first adb use. Resolution is
    # deferred because a Windows-on-Snapdragon run has no adb leg at all.
    serial: str | None = None
    # Interpreter for the workload's pytest run. None builds a cached venv from
    # the bundle's own requirements.txt (see LocalDeviceFarm._workload_python).
    workload_python: str | None = None


def get_local_devicefarm_config() -> LocalDeviceFarmConfig:
    """Read serial / run-directory / interpreter overrides from the environment."""
    runs_dir = os.environ.get(RUNS_DIR_ENVVAR)
    return LocalDeviceFarmConfig(
        runs_root=Path(runs_dir)
        if runs_dir
        else Path(LOCAL_STORE_DEFAULT_PATH) / "local_devicefarm_runs",
        serial=os.environ.get(SERIAL_ENVVAR),
        workload_python=os.environ.get(WORKLOAD_PYTHON_ENVVAR),
    )


def _new_job_id() -> str:
    return f"local-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"


def _materialize_entries(entries: list[tuple[str, str]], dest: Path) -> None:
    """Lay a (abs_path, arcname) bundle out under ``dest``.

    Hardlinked wherever the filesystem allows: a genie bundle runs to several GB
    and the staging helpers go out of their way not to copy it.
    """
    safe_root = dest.resolve()
    for src_path, arcname in entries:
        target = (safe_root / arcname).resolve()
        if not str(target).startswith(str(safe_root) + os.sep):
            raise ValueError(f"Entry escapes the staging root: {arcname}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
        try:
            os.link(src_path, target)
        except OSError:
            shutil.copyfile(src_path, target)


def _venv_python(venv_dir: Path) -> Path:
    """Interpreter path inside a venv, on either host OS."""
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _isolated_env() -> dict[str, str]:
    """The environment minus anything that would leak this repo into a workload.

    On QDC and AWS the test host is a bare machine, so a bundle only ever sees
    its own requirements.txt. Dropping PYTHONPATH keeps that true here, where
    the caller is usually running out of a checkout on sys.path.
    """
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def _check_deadline(cmd: list[str], deadline: float, timeout: int) -> None:
    if time.monotonic() > deadline:
        raise TimeoutError(f"{cmd[0]} exceeded the {timeout}s local job timeout")


# Poll interval for _exec's deadline check when the subprocess produces no
# output -- short enough that a hung, silent process is still killed promptly.
_DEADLINE_POLL_SECONDS = 1.0


def _pump_stdout_to_queue(stdout: object, out_queue: queue.Queue) -> None:
    """Reader-thread target: forward lines to ``out_queue``, then a sentinel.

    Runs on its own thread so a wedged, silent subprocess can't block the
    caller's ability to poll the deadline in ``_exec``.
    """
    for line in stdout:  # type: ignore[attr-defined]
        out_queue.put(line)
    out_queue.put(None)


def _require_native_host(entry_script: str) -> None:
    """Refuse a device-side bundle unless this machine can actually be the device.

    These bundles hold a script the device runs itself, so "local" means the
    submitting machine is the target. Checked rather than attempted because the
    alternative failure is opaque: staging aarch64-oe genie binaries onto an x86
    workstation and running them surfaces as an exec-format error pages deep in
    a log.
    """
    windows_script = _is_windows_entry_script(entry_script)
    if windows_script and os.name != "nt":
        raise NotImplementedError(
            f"{entry_script!r} is a Windows-on-Snapdragon entry script, which the "
            f"device runs itself -- this host is {os.name!r}, not Windows. Submit "
            "from the Snapdragon Windows machine, or use the qdc backend to drive "
            "one remotely."
        )
    if not windows_script and os.name == "nt":
        raise NotImplementedError(
            f"{entry_script!r} is a Linux entry script, which the device runs "
            "itself -- this host is Windows. Submit from the Linux device, or use "
            "the qdc backend to drive one remotely."
        )
    machine = platform.machine().lower()
    if machine not in ("aarch64", "arm64"):
        raise NotImplementedError(
            f"{entry_script!r} runs on the Snapdragon device itself, but this host "
            f"is {platform.machine()!r}. Submit from the device, or use the qdc "
            "backend to drive one remotely."
        )


def _is_windows_entry_script(entry_script: str) -> bool:
    r"""Whether the entry script is a Windows-on-Snapdragon one (``C:\...``)."""
    return bool(re.match(r"^[A-Za-z]:[\\/]", entry_script.split()[-1]))


def _device_root_from_entry_script(entry_script: str) -> str:
    r"""Directory the entry script expects its bundle to have been staged in.

    ``entry_script`` is a device-side command whose last token is the script
    path (e.g. ``"/bin/bash /data/local/tmp/TestContent/run_linux.sh"`` or
    ``"C:\\Temp\\TestContent\\run_windows.ps1"``); the test framework is
    responsible for putting the bundle next to it.
    """
    script_path = entry_script.split()[-1]
    if _is_windows_entry_script(entry_script):
        device_root = ntpath.normpath(ntpath.dirname(script_path))
        if not device_root.lower().startswith(_WINDOWS_DEVICE_ROOT_PREFIX):
            raise ValueError(
                f"{entry_script!r} expects its bundle staged at {device_root!r}, "
                f"which is outside the expected {_WINDOWS_DEVICE_ROOT_PREFIX!r} "
                "on-device root."
            )
        return device_root
    if not script_path.startswith("/"):
        raise NotImplementedError(
            f"Cannot tell where {entry_script!r} expects its bundle: the local "
            "backend understands POSIX device paths and Windows drive paths."
        )
    device_root = posixpath.normpath(posixpath.dirname(script_path))
    if not device_root.startswith(_POSIX_DEVICE_ROOT_PREFIX):
        raise ValueError(
            f"{entry_script!r} expects its bundle staged at {device_root!r}, "
            f"which is outside the expected {_POSIX_DEVICE_ROOT_PREFIX!r} "
            "on-device root."
        )
    return device_root


class LocalDeviceFarm(DeviceFarm):
    """Runs device-farm bundles against an adb-attached device on this host."""

    def __init__(self, config: LocalDeviceFarmConfig | None = None) -> None:
        self.config = config or get_local_devicefarm_config()
        self.config.runs_root.mkdir(parents=True, exist_ok=True)
        self._serial: str | None = None
        # Set by get_job_log_files, read by download_job_log_files -- the same
        # (list -> download) call order the cloud backends are driven with.
        self._log_dir: Path | None = None

    @property
    def serial(self) -> str:
        """The adb serial, resolved (and cached) on first use."""
        if self._serial is None:
            self._serial = resolve_serial(self.config.serial)
        return self._serial

    # ---- run directories ------------------------------------------------

    def _run_dir(self, job_id: str) -> Path:
        if not _JOB_ID_RE.match(job_id):
            raise ValueError(f"{job_id!r} is not a local device-farm job id.")
        return self.config.runs_root / job_id

    def _read_status(self, job_id: str) -> dict:
        status_path = self._run_dir(job_id) / _STATUS_FILE
        if not status_path.is_file():
            raise RuntimeError(
                f"No local run recorded for job {job_id} (expected "
                f"{status_path}). Local runs live on the host that submitted "
                "them; re-submit rather than collecting elsewhere."
            )
        with status_path.open(encoding="utf-8") as f:
            return json.load(f)

    def _write_status(self, run_dir: Path, result: str, reason: str | None) -> None:
        payload = {"status": _STATUS_COMPLETED, "result": result, "reason": reason}
        with (run_dir / _STATUS_FILE).open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    # ---- workload interpreter -------------------------------------------

    def _workload_python(self, artifact_dir: Path) -> str:
        """Interpreter to run the bundle's pytest suite with.

        The device scripts pin their own Appium/pytest versions, and the two
        workloads pin mutually incompatible ones (Appium 2.7 + pytest 7 for
        Genie, Appium 5.2 + pytest 8 for GenieX), so neither can be installed
        into the caller's environment. Each requirements.txt therefore gets its
        own cached venv, keyed on the file's digest.
        """
        if self.config.workload_python:
            return self.config.workload_python
        requirements = artifact_dir / "requirements.txt"
        if not requirements.is_file():
            return sys.executable

        digest = hashlib.sha256(requirements.read_bytes()).hexdigest()[:12]
        venv_dir = self.config.runs_root / "venvs" / digest
        python = _venv_python(venv_dir)
        with FileLock(str(self.config.runs_root / f"venv-{digest}.lock")):
            if (venv_dir / _VENV_READY_FILE).is_file():
                return str(python)
            logger.info("Building workload venv for %s", requirements)
            shutil.rmtree(venv_dir, ignore_errors=True)
            subprocess.run(
                [sys.executable, "-m", "venv", str(venv_dir)],
                check=True,
                env=_isolated_env(),
                timeout=300,
            )
            subprocess.run(
                [str(python), "-m", "pip", "install", "-q", "-r", str(requirements)],
                check=True,
                env=_isolated_env(),
                timeout=600,
            )
            (venv_dir / _VENV_READY_FILE).touch()
        return str(python)

    # ---- submit ---------------------------------------------------------

    def submit_bundle(
        self,
        hub_device_name: str,
        entries: list[tuple[str, str]],
        entry_script: str | None,
        job_name: str,
        timeout: int = DEFAULT_JOB_TIMEOUT,
        job_timeout: int | None = None,
    ) -> str:
        if job_timeout is not None:
            timeout = job_timeout
        job_id = _new_job_id()
        run_dir = self._run_dir(job_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        # One device: queue rather than interleave, even across processes -- the
        # perf-collection submit loop fires every (model, precision) combination
        # back to back.
        with FileLock(str(self.config.runs_root / "device.lock")):
            try:
                if entry_script is None:
                    self._log_target_device(hub_device_name)
                    logger.info(
                        "Running %r on adb device %s (job %s)",
                        job_name,
                        self.serial,
                        job_id,
                    )
                    # Android bundles are driven from the host, so they stage
                    # inside the run directory.
                    artifact_dir = run_dir / "artifact"
                    _materialize_entries(entries, artifact_dir)
                    passed, reason = self._run_android(run_dir, artifact_dir, timeout)
                else:
                    _require_native_host(entry_script)
                    logger.info(
                        "Running %r on this machine, which is the device (job %s)",
                        job_name,
                        job_id,
                    )
                    passed, reason = self._run_linux_or_windows(
                        run_dir, entries, entry_script, timeout
                    )
            except Exception as err:
                self._write_status(
                    run_dir, _RESULT_FAILED, f"{type(err).__name__}: {err}"
                )
                raise
        self._write_status(
            run_dir, _RESULT_PASSED if passed else _RESULT_FAILED, reason
        )
        return job_id

    def _log_target_device(self, hub_device_name: str) -> None:
        """Log what is actually attached next to what the caller asked for.

        Not a gate: a local run is deliberately whatever hardware is plugged in,
        and the caller's hub device name only selects which release asset was
        fetched. Logging both is what makes a mismatched run diagnosable.
        """
        props = subprocess.run(
            _adb(
                self.serial,
                "shell",
                "getprop ro.soc.model; getprop ro.product.model",
            ),
            check=False,
            capture_output=True,
            text=True,
        ).stdout.split()
        logger.info(
            "Bundle was built for hub device %r; attached device %s reports %s",
            hub_device_name,
            self.serial,
            " / ".join(props) if props else "<no properties>",
        )

    def _base_env(self, artifact_dir: Path) -> dict[str, str]:
        env = _isolated_env()
        env.update(
            {
                # No Appium server on a dev host; the suites drive plain adb.
                "QAIHM_SKIP_APPIUM": "1",
                # QDC's equivalent host path is /qdc/appium (the scripts' default).
                "QAIHM_HOST_ARTIFACT_ROOT": str(artifact_dir),
            }
        )
        return env

    def _adb_env(self, artifact_dir: Path) -> dict[str, str]:
        """``_base_env`` plus the adb targeting the device scripts expect."""
        env = self._base_env(artifact_dir)
        # Bare `adb` in the device scripts then targets this device.
        env["ANDROID_SERIAL"] = self.serial
        # Read only for an Appium display-name capability nothing uses.
        env["ANDROID_DEVICE_VERSION"] = self.serial
        return env

    def _run_android(
        self, run_dir: Path, artifact_dir: Path, timeout: int
    ) -> tuple[bool, str | None]:
        """Run an Android test package (``tests/`` + requirements.txt) on this host."""
        tests_dir = artifact_dir / "tests"
        if not tests_dir.is_dir():
            return False, f"Bundle has no tests/ directory at {tests_dir}"
        python = self._workload_python(artifact_dir)
        rc = self._exec(
            [
                python,
                "-m",
                "pytest",
                "-s",
                str(tests_dir),
                f"--junitxml={run_dir / 'results.xml'}",
            ],
            cwd=artifact_dir,
            env=self._adb_env(artifact_dir),
            timeout=timeout,
            log_path=run_dir / _HOST_LOG_FILE,
        )
        self._pull_device_logs(run_dir)
        if rc != 0:
            return (
                False,
                f"Workload pytest run exited {rc}; see {run_dir / _HOST_LOG_FILE}",
            )
        return True, None

    def _run_linux_or_windows(
        self,
        run_dir: Path,
        entries: list[tuple[str, str]],
        entry_script: str,
        timeout: int,
    ) -> tuple[bool, str | None]:
        """Stage a device-side bundle into its own directory and run it here.

        No adb: an IoT-Linux or Windows-on-Snapdragon bundle holds a script the
        device executes itself, and this machine is that device. The bundle is
        materialized straight into the script's directory rather than into the
        run directory first -- these carry a multi-GB genie bundle, and the
        script's directory is usually on a different filesystem from the run
        directory, so staging twice would mean really copying it. The script
        wipes that directory on exit, exactly as it does under QDC.
        """
        windows = _is_windows_entry_script(entry_script)
        script_path = entry_script.split()[-1]
        device_root = Path(_device_root_from_entry_script(entry_script))
        log_path = run_dir / _HOST_LOG_FILE

        shutil.rmtree(device_root, ignore_errors=True)
        device_root.mkdir(parents=True, exist_ok=True)
        _materialize_entries(entries, device_root)

        cmd = (
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                script_path,
            ]
            if windows
            else entry_script.split()
        )
        rc = self._exec(
            cmd,
            cwd=device_root,
            env=self._base_env(device_root),
            timeout=timeout,
            log_path=log_path,
        )
        self._collect_local_device_logs(run_dir, windows)
        if rc != 0:
            return False, f"{entry_script} exited {rc}; see {log_path}"
        return True, None

    def _collect_local_device_logs(self, run_dir: Path, windows: bool) -> None:
        """Copy whichever local output directory the script wrote into the run dir.

        A plain copy, not an adb pull: the script ran on this machine. Several
        candidates per platform because the genie and geniex scripts disagree on
        the name; see WINDOWS_DEVICE_LOGS_DIRS.
        """
        candidates = WINDOWS_DEVICE_LOGS_DIRS if windows else POSIX_DEVICE_LOGS_DIRS
        dest = run_dir / RUN_DEVICE_LOGS_SUBDIR
        shutil.rmtree(dest, ignore_errors=True)
        for candidate in candidates:
            if Path(candidate).is_dir():
                shutil.copytree(candidate, dest, dirs_exist_ok=True)
                logger.info("Collected device logs from %s", candidate)
                return
        logger.warning(
            "None of %s exists; the workload produced no logs to collect.",
            ", ".join(candidates),
        )

    def _pull_device_logs(self, run_dir: Path) -> None:
        """Copy the on-device output directory into the run directory.

        Best effort, exactly like the AWS backend's post_test pull: a workload
        that died early may have left nothing to fetch, and an empty log
        listing is already a failure the callers report.
        """
        dest = run_dir / RUN_DEVICE_LOGS_SUBDIR
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        # Explicit dest + "/." so adb never picks the directory name; some
        # Windows adb builds truncate its last character.
        self._exec(
            _adb(self.serial, "pull", f"{DEVICE_LOGS_DIR}/.", str(dest)),
            cwd=run_dir,
            env=_isolated_env(),
            timeout=DEFAULT_JOB_TIMEOUT,
            log_path=run_dir / _HOST_LOG_FILE,
        )

    def _exec(
        self,
        cmd: list[str],
        cwd: Path,
        env: dict[str, str],
        timeout: int,
        log_path: Path,
    ) -> int:
        """Run ``cmd``, teeing its merged output to ``log_path`` and the logger.

        Teed rather than captured because a Genie perf sweep plus the grace2
        accuracy pass runs for hours; the log has to be readable while it runs.
        """
        logger.info("$ %s", " ".join(cmd))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + timeout
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n$ {' '.join(cmd)}\n")
            log.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            # A silent, wedged workload never yields a line for the loop below
            # to read, so the deadline is checked from a separate thread's
            # queue rather than between iterations of `for line in proc.stdout`.
            out_queue: queue.Queue = queue.Queue()
            reader = threading.Thread(
                target=_pump_stdout_to_queue, args=(proc.stdout, out_queue)
            )
            reader.daemon = True
            reader.start()
            try:
                while True:
                    try:
                        line = out_queue.get(timeout=_DEADLINE_POLL_SECONDS)
                    except queue.Empty:
                        _check_deadline(cmd, deadline, timeout)
                        continue
                    if line is None:
                        break
                    log.write(line)
                    log.flush()
                    logger.info("%s", line.rstrip())
                    _check_deadline(cmd, deadline, timeout)
                return proc.wait()
            except BaseException:
                proc.kill()
                proc.wait()
                raise

    # ---- poll -----------------------------------------------------------

    def status(self, job_id: str, timeout: int = DEFAULT_JOB_TIMEOUT) -> str:
        # submit_bundle blocks until the run is over, so a recorded job is
        # always already terminal -- nothing here can be pending.
        return str(self._read_status(job_id)["status"])

    def is_done(self, job_id: str) -> bool:
        self._read_status(job_id)
        return True

    def result(self, job_id: str) -> str | None:
        return self._read_status(job_id).get("result")

    def is_successful(self, result: str | None) -> bool:
        return result == _RESULT_PASSED

    # ---- log retrieval --------------------------------------------------

    def get_job_log_files(
        self, job_id: str, wait_for_logs: bool = False
    ) -> list[LocalLogFile]:
        """List every file pulled from the device, one entry per file.

        Per-file (not one entry for the whole directory) so callers' filename
        matching -- "genie" in filename, ``profile*.json``, "eval_outputs" --
        works exactly as it does against QDC and AWS listings.
        """
        log_dir = self._run_dir(job_id) / RUN_DEVICE_LOGS_SUBDIR
        self._log_dir = log_dir
        if not log_dir.is_dir():
            return []
        files: list[LocalLogFile] = []
        for root, _, filenames in os.walk(log_dir):
            for fn in filenames:
                rel = os.path.relpath(os.path.join(root, fn), log_dir)
                files.append(LocalLogFile(filename=rel.replace(os.sep, "/")))
        return files

    def download_job_log_files(self, filename: str, target_path: str) -> None:
        """Zip-wrap one already-pulled file at ``target_path``.

        Matches the single-entry zip the cloud backends hand back, which callers
        unpack themselves. Raises when the file is absent; the base class's
        ``try_download_job_log_files`` turns that into a bool.
        """
        if self._log_dir is None:
            raise RuntimeError("get_job_log_files must be called before this method")
        abs_path = self._log_dir / filename
        if not abs_path.is_file():
            raise FileNotFoundError(str(abs_path))
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        with zipfile.ZipFile(target_path, "w", zipfile.ZIP_STORED) as zf:
            zf.write(abs_path, arcname=os.path.basename(filename))
