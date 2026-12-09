# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import json
import sys
import time
import zipfile
from pathlib import Path

import pytest

from qai_hub_models.scripts.run_geniex_bench_benchmarks import (
    _bundle_context_lengths as geniex_bundle_context_lengths,
)
from qai_hub_models.utils.devicefarm.backends.local.local import (
    RUN_DEVICE_LOGS_SUBDIR,
    LocalDeviceFarm,
    LocalDeviceFarmConfig,
    _device_root_from_entry_script,
    _is_windows_entry_script,
    _isolated_env,
    _materialize_entries,
    _new_job_id,
    _require_native_host,
    _venv_python,
)
from qai_hub_models.utils.llm.genie.jobs import (
    _bundle_context_lengths as genie_bundle_context_lengths,
)


@pytest.mark.parametrize(
    ("runtime", "precision"),
    [
        ("geniex_qairt", "w4a16"),
        ("RUNTIME_GENIEX_QAIRT", "PRECISION_W4A16"),
    ],
    ids=["pre-proto", "proto"],
)
def test_bundle_context_lengths_reads_both_metadata_formats(
    tmp_path: Path, runtime: str, precision: str
) -> None:
    metadata = {
        "runtime": runtime,
        "precision": precision,
        "genie": {"context_lengths": [512, 1024, 4096]},
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    assert geniex_bundle_context_lengths("m", tmp_path) == [512, 1024, 4096]
    assert genie_bundle_context_lengths(tmp_path) == [512, 1024, 4096]


def test_bundle_context_lengths_missing_genie(tmp_path: Path) -> None:
    (tmp_path / "metadata.json").write_text(json.dumps({"runtime": "genie"}))
    with pytest.raises(RuntimeError):
        geniex_bundle_context_lengths("m", tmp_path)
    with pytest.raises(RuntimeError):
        genie_bundle_context_lengths(tmp_path)


@pytest.fixture
def farm(tmp_path: Path) -> LocalDeviceFarm:
    return LocalDeviceFarm(
        LocalDeviceFarmConfig(serial="deadbeef", runs_root=tmp_path / "runs")
    )


def _record_run(farm: LocalDeviceFarm, result: str = "PASSED") -> str:
    job_id = _new_job_id()
    run_dir = farm.config.runs_root / job_id
    run_dir.mkdir(parents=True)
    with (run_dir / "status.json").open("w", encoding="utf-8") as f:
        json.dump({"status": "COMPLETED", "result": result, "reason": None}, f)
    return job_id


def test_materialize_entries_lays_out_arcnames(tmp_path: Path) -> None:
    src = tmp_path / "genie.log"
    src.write_text("hello", encoding="utf-8")
    dest = tmp_path / "artifact"
    dest.mkdir()

    _materialize_entries([(str(src), "genie_bundle/nested/genie.log")], dest)

    assert (dest / "genie_bundle/nested/genie.log").read_text(
        encoding="utf-8"
    ) == "hello"


def test_materialize_entries_rejects_escaping_arcname(tmp_path: Path) -> None:
    src = tmp_path / "f.txt"
    src.write_text("x", encoding="utf-8")
    dest = tmp_path / "artifact"
    dest.mkdir()

    with pytest.raises(ValueError, match="escapes the staging root"):
        _materialize_entries([(str(src), "../escaped.txt")], dest)


def test_status_and_result_read_the_run_record(farm: LocalDeviceFarm) -> None:
    job_id = _record_run(farm, result="FAILED")

    assert farm.status(job_id) == "COMPLETED"
    assert farm.result(job_id) == "FAILED"
    assert not farm.is_successful(farm.result(job_id))
    assert farm.is_successful("PASSED")


def test_unknown_job_id_is_rejected(farm: LocalDeviceFarm) -> None:
    with pytest.raises(ValueError, match="not a local device-farm job id"):
        farm.status("../../etc/passwd")


def test_missing_run_directory_explains_itself(farm: LocalDeviceFarm) -> None:
    with pytest.raises(RuntimeError, match="No local run recorded"):
        farm.status(_new_job_id())


def test_log_listing_is_per_file_and_downloads_zip_wrapped(
    farm: LocalDeviceFarm, tmp_path: Path
) -> None:
    job_id = _record_run(farm)
    logs = farm.config.runs_root / job_id / RUN_DEVICE_LOGS_SUBDIR
    (logs / "sub").mkdir(parents=True)
    (logs / "genie.log").write_text("device output", encoding="utf-8")
    (logs / "sub" / "profile0.json").write_text("{}", encoding="utf-8")

    assert {f.filename for f in farm.get_job_log_files(job_id)} == {
        "genie.log",
        "sub/profile0.json",
    }

    target = tmp_path / "out" / "genie.log.zip"
    farm.download_job_log_files("genie.log", str(target))
    with zipfile.ZipFile(target) as zf:
        assert zf.read("genie.log").decode() == "device output"


def test_log_listing_is_empty_when_nothing_was_pulled(farm: LocalDeviceFarm) -> None:
    assert farm.get_job_log_files(_record_run(farm)) == []


def test_download_before_listing_is_an_error(farm: LocalDeviceFarm) -> None:
    with pytest.raises(RuntimeError, match="get_job_log_files must be called"):
        farm.download_job_log_files("genie.log", "/tmp/unused.zip")


def test_missing_log_file_raises_for_the_best_effort_wrapper(
    farm: LocalDeviceFarm, tmp_path: Path
) -> None:
    job_id = _record_run(farm)
    (farm.config.runs_root / job_id / RUN_DEVICE_LOGS_SUBDIR).mkdir()
    farm.get_job_log_files(job_id)

    assert not farm.try_download_job_log_files(
        "absent.log", str(tmp_path / "absent.zip")
    )


def test_device_root_comes_from_the_entry_script_path() -> None:
    assert (
        _device_root_from_entry_script(
            "/bin/bash /data/local/tmp/TestContent/run_linux.sh"
        )
        == "/data/local/tmp/TestContent"
    )


def test_windows_device_root_comes_from_the_entry_script_path() -> None:
    assert (
        _device_root_from_entry_script("C:\\Temp\\TestContent\\run_windows.ps1")
        == "C:\\Temp\\TestContent"
    )


@pytest.mark.parametrize(
    ("entry_script", "expected"),
    [
        ("C:\\Temp\\TestContent\\run_windows.ps1", True),
        ("C:/Temp/TestContent/run_windows.ps1", True),
        ("/bin/bash /data/local/tmp/TestContent/run_linux.sh", False),
    ],
)
def test_windows_entry_scripts_are_recognized(
    entry_script: str, expected: bool
) -> None:
    assert _is_windows_entry_script(entry_script) is expected


def test_unrecognized_entry_script_path_is_refused() -> None:
    with pytest.raises(NotImplementedError, match="Cannot tell where"):
        _device_root_from_entry_script("run_somewhere.sh")


WINDOWS_ENTRY_SCRIPT = "C:\\Temp\\TestContent\\run_windows.ps1"
LINUX_ENTRY_SCRIPT = "/bin/bash /data/local/tmp/TestContent/run_linux.sh"


def test_windows_bundle_refuses_a_non_windows_host() -> None:
    # A Windows-on-Snapdragon bundle is a device-side script, so a Linux host
    # cannot stand in for the device -- and must say so rather than reaching
    # for adb, which is Android's transport only.
    with pytest.raises(NotImplementedError, match="not Windows"):
        _require_native_host(WINDOWS_ENTRY_SCRIPT)


def test_linux_bundle_refuses_a_non_arm_host() -> None:
    # An x86 workstation is the likely mistake here: the bundle's genie binaries
    # are aarch64-oe, so running them would fail deep inside the script instead.
    with pytest.raises(NotImplementedError, match="but this host is"):
        _require_native_host(LINUX_ENTRY_SCRIPT)


def test_entry_script_bundle_never_touches_adb(
    farm: LocalDeviceFarm, tmp_path: Path
) -> None:
    src = tmp_path / "run_linux.sh"
    src.write_text("#!/bin/bash\ntrue\n", encoding="utf-8")
    # A serial that no adb would ever resolve: the run must fail on the host
    # check, proving the Linux path does not reach for a device.
    farm._serial = "no-such-device"

    with pytest.raises(NotImplementedError):
        farm.submit_bundle(
            "Dragonwing IQ-9075 EVK",
            [(str(src), "run_linux.sh")],
            LINUX_ENTRY_SCRIPT,
            "linux job",
        )


def test_native_host_failure_is_recorded_not_swallowed(
    farm: LocalDeviceFarm, tmp_path: Path
) -> None:
    src = tmp_path / "run_windows.ps1"
    src.write_text("Write-Host hi\n", encoding="utf-8")
    with pytest.raises(NotImplementedError):
        farm.submit_bundle(
            "Snapdragon X Elite CRD",
            [(str(src), "run_windows.ps1")],
            WINDOWS_ENTRY_SCRIPT,
            "windows job",
        )

    # The run directory exists with a FAILED record carrying the reason, so a
    # later collect explains itself instead of hitting a missing-run error.
    runs = [d for d in farm.config.runs_root.iterdir() if d.name.startswith("local-")]
    assert len(runs) == 1
    status = json.loads((runs[0] / "status.json").read_text(encoding="utf-8"))
    assert status["result"] == "FAILED"
    assert "run_windows.ps1" in status["reason"]


def test_venv_interpreter_is_host_specific(tmp_path: Path) -> None:
    import os

    expected = (
        tmp_path / "Scripts" / "python.exe"
        if os.name == "nt"
        else tmp_path / "bin" / "python"
    )
    assert _venv_python(tmp_path) == expected


def test_serial_is_not_resolved_until_adb_is_needed(tmp_path: Path) -> None:
    # Constructing the backend must not require an attached device: a Windows
    # run has no adb leg at all.
    farm = LocalDeviceFarm(LocalDeviceFarmConfig(runs_root=tmp_path / "runs"))
    assert farm._serial is None


def test_exec_enforces_the_deadline_on_a_silent_hang(
    farm: LocalDeviceFarm, tmp_path: Path
) -> None:
    # No stdout at all before it sleeps: the deadline must still be enforced
    # by the reader-thread polling, not by a line arriving to check it.
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="exceeded the"):
        farm._exec(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            cwd=tmp_path,
            env=_isolated_env(),
            timeout=1,
            log_path=tmp_path / "host.log",
        )
    assert time.monotonic() - start < 4


def test_exec_returns_the_exit_code_for_a_fast_no_output_command(
    farm: LocalDeviceFarm, tmp_path: Path
) -> None:
    rc = farm._exec(
        [sys.executable, "-c", "pass"],
        cwd=tmp_path,
        env=_isolated_env(),
        timeout=30,
        log_path=tmp_path / "host.log",
    )
    assert rc == 0
