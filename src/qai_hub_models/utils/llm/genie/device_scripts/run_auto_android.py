# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""
Appium/PyTest test script for running Genie on automotive (auto) devices.

This is a template file — the ``<<HEXAGON_VERSION>>`` placeholder is
substituted at artifact-build time by ``GenieAutoArtifactHandler.create_artifact``.

Requires:
  - An Android device reachable over ADB.
  - An Appium server running on localhost:4723.
  - ANDROID_DEVICE_VERSION env var set to the target device name.
  - The genie_bundle (including qairt_sdk.zip) already pushed to the device.
"""

import os
import re
import subprocess
import sys

import pytest
from appium import webdriver
from appium.options.common import AppiumOptions


def _adb_serials() -> list[str]:
    out = subprocess.run(
        ["adb", "devices"], capture_output=True, text=True, check=True
    ).stdout
    serials = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) == 2 and parts[1] == "device":
            serials.append(parts[0])
    return serials


# Nord's Linux host VM has no getprop and no FastRPC client nodes (only a
# ``fastrpc_debug`` file, hence the dash in the pattern), so sdk/rpc tell it apart.
_PROBE = (
    "echo sdk=$(getprop ro.build.version.sdk) "
    "tmp=$([ -w /data/local/tmp ] && echo y || echo n) "
    "rpc=$(ls /dev | grep -E '^(fastrpc|adsprpc|cdsprpc)-' | tr '\\n' ',')"
)
# Anchored so a shell that echoes the command back cannot match.
_FACTS = re.compile(r"^sdk=(\d+) tmp=y rpc=(\S+)$", re.MULTILINE)


def _can_run_genie(serial: str) -> tuple[bool, str]:
    """
    Probe one adb device for what Genie needs: Android, a writable
    /data/local/tmp and a FastRPC client node. Returns (ok, evidence) so a
    failed selection can list why each candidate was rejected.
    """
    try:
        out = subprocess.run(
            ["adb", "-s", serial, "shell", _PROBE],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        ).stdout.replace("\r", "")
    except subprocess.TimeoutExpired:
        return False, "probe timed out"
    return _FACTS.search(out) is not None, out.strip()


def _select_adb_device() -> str:
    """
    Pick the adb device Genie must run on and export it as ANDROID_SERIAL.

    Auto targets such as Nord expose several adb devices (one per VM), and only
    the VM that owns the NPU can run Genie, so bare ``adb`` fails with "more
    than one device/emulator". Choose by capability, not by address or order.
    Fail with every candidate's probe output if none or several qualify.
    """
    serials = _adb_serials()
    if not serials:
        raise RuntimeError("adb sees no devices in state 'device'")
    if len(serials) == 1:
        chosen = serials[0]
    else:
        results = {s: _can_run_genie(s) for s in serials}
        ok = [s for s, (good, _) in results.items() if good]
        if len(ok) != 1:
            detail = "\n".join(f"  {s}: ok={g} {e}" for s, (g, e) in results.items())
            raise RuntimeError(
                f"Expected exactly one adb device able to run Genie, found {len(ok)}:\n"
                + detail
            )
        chosen = ok[0]
    os.environ["ANDROID_SERIAL"] = chosen
    print(f"Selected adb device {chosen} out of {serials}", flush=True)
    return chosen


ADB_SERIAL = _select_adb_device()

options = AppiumOptions()
options.set_capability("automationName", "UiAutomator2")
options.set_capability("platformName", "Android")
options.set_capability("deviceName", os.getenv("ANDROID_DEVICE_VERSION"))
options.set_capability("appium:udid", ADB_SERIAL)
options.set_capability("appium:androidInstallTimeout", 300000)  # 5 minutes
options.set_capability("appium:adbExecTimeout", 300000)  # 5 minutes


def _set_package_verifier(enabled: bool) -> None:
    # Play Protect blocks Appium's unsigned settings_apk-debug.apk install,
    # which surfaces as an adb-install timeout. Toggle both flags off before
    # Appium starts and restore them in teardown.
    value = "1" if enabled else "0"
    for key in ("package_verifier_enable", "verifier_verify_adb_installs"):
        subprocess.run(
            ["adb", "shell", "settings", "put", "global", key, value],
            check=False,
        )


class TestGenie:
    @pytest.fixture
    def driver(self) -> webdriver.Remote:
        _set_package_verifier(False)
        try:
            return webdriver.Remote(
                command_executor="http://127.0.0.1:4723/wd/hub", options=options
            )
        finally:
            _set_package_verifier(True)

    def test_genie(self) -> None:
        # Use pre-uploaded QAIRT SDK for auto devices
        # script to set environment variables
        # run genie-t2t-run on the device
        num_trials = int("<<NUM_TRIALS>>")
        trial_commands = []
        for i in range(num_trials):
            trial_commands.append(
                f'sed -i \'s/"seed": [0-9]*/"seed": {i}/\' genie_config.json'
            )
            trial_commands.append(
                f"genie_retry genie-t2t-run -c genie_config.json --prompt_file sample_prompt.txt --profile /data/local/tmp/<<DEVICE_LOGS_DIR>>/profile{i}.json 2>>/data/local/tmp/<<DEVICE_LOGS_DIR>>/genie_stderr.log"
            )
        full_genie_command = " && ".join(trial_commands)
        qairt_path = "/data/local/tmp/genie_bundle/qairt"
        genie_script = f"""set -e
# We pipe genie output through `tee` (below) so it shows up on adb stdout
# (and thus in the captured proc.stdout) even when a failed QDC job never
# makes the on-device log files available. pipefail keeps the pipeline's
# exit status tied to genie rather than to tee, which always succeeds.
set -o pipefail
# Drop per-job state on exit; keep device_logs.
cleanup_device() {{
    rm -rf /data/local/tmp/genie_bundle \\
           /data/local/tmp/qxa.qa_adsplib 2>/dev/null || true
}}
trap cleanup_device EXIT
# genie-t2t-run fails randomly on QDC devices; give each invocation one retry
# before letting the failure (and set -e) abort the whole job. Redirect stderr
# to a log file: QDC flags jobs Unsuccessful on any stderr output (PR #3641).
genie_retry() {{
    tmp_out=$(mktemp)
    if ! "$@" | tee "$tmp_out"; then
        if grep -q "Context Size was exhausted" "$tmp_out"; then
            echo "genie_retry: context size exhausted, skipping retry: $*" >&2
        else
            echo "genie_retry: command failed, retrying once: $*" >&2
            "$@"
        fi
    fi
    rm -f "$tmp_out"
}}
cd /data/local/tmp/genie_bundle
unzip_qairt() {{
    rm -rf {qairt_path}
    unzip -q qairt_sdk.zip -d {qairt_path}
}}
unzip_qairt || {{
    echo "unzip failed, retrying once" >&2
    unzip_qairt
}}
# Some SDK zips nest the SDK under a single top-level dir (2.42's artifact/,
# so lib is at artifact/lib); newer ones put lib/ at the zip root. Hoist the
# nested case so {qairt_path}/lib is the SDK root either way.
if [ ! -d {qairt_path}/lib ]; then
    for d in {qairt_path}/*/; do
        [ -d "$d/lib" ] || continue
        mv "$d"* {qairt_path}/
        rmdir "$d"
        break
    done
fi
[ -d {qairt_path}/lib ] || {{
    echo "FATAL: no lib/ found in qairt_sdk.zip (unexpected SDK layout)" >&2
    exit 1
}}
export QAIRT_HOME={qairt_path}
export PATH={qairt_path}/bin/aarch64-android:${{PATH}}
export LD_LIBRARY_PATH={qairt_path}/lib/aarch64-android
export ADSP_LIBRARY_PATH={qairt_path}/lib/hexagon-<<HEXAGON_VERSION>>/unsigned
cp /data/local/tmp/qxa.qa_adsplib/libc++.so.1 ${{ADSP_LIBRARY_PATH}}/
cp /data/local/tmp/qxa.qa_adsplib/libc++abi.so.1 ${{ADSP_LIBRARY_PATH}}/
# Drop stale logs from a prior job on this shared device.
rm -rf /data/local/tmp/<<DEVICE_LOGS_DIR>>
mkdir -p /data/local/tmp/<<DEVICE_LOGS_DIR>>
# Cap generation for perf so a diverging model can't stall profiling.
sed -i 's/"max-num-tokens": [0-9]*/"max-num-tokens": 128/' genie_config.json
genie_retry genie-t2t-run -c genie_config.json --prompt_file sample_prompt.txt 2>>/data/local/tmp/<<DEVICE_LOGS_DIR>>/genie_stderr.log | tee /data/local/tmp/<<DEVICE_LOGS_DIR>>/genie.log
{full_genie_command}

PROMPT_DIR=/data/local/tmp/genie_bundle/prompts
EVAL_OUTPUT_FILE=/data/local/tmp/<<DEVICE_LOGS_DIR>>/eval_outputs.txt
if [ -d "$PROMPT_DIR" ]; then
    # The perf sweep above left the seed at {num_trials - 1}; reset to the
    # bundle's nominal default so eval isn't silently run at a different seed.
    sed -i 's/"seed": [0-9]*/"seed": 42/' genie_config.json
    sed -i 's/"max-num-tokens": [0-9]*/"max-num-tokens": 2048/' genie_config.json
    # Switch to power_saver perf_profile: sustained burst thermal-throttles and kills the eval loop on QDC SM8750.
    sed -i 's/"perf_profile": "[^"]*"/"perf_profile": "power_saver"/' htp_backend_ext_config.json
    > "$EVAL_OUTPUT_FILE"
    for prompt_file in $PROMPT_DIR/prompt_*.txt; do
        idx=$(basename "$prompt_file" | sed 's/prompt_\\([0-9]*\\)\\.txt/\\1/')
        echo "===EVAL_IDX_${{idx}}===" | tee -a "$EVAL_OUTPUT_FILE"
        genie_retry genie-t2t-run -c genie_config.json --prompt_file "$prompt_file" 2>&1 | tee -a "$EVAL_OUTPUT_FILE"
        # Short inter-prompt cooldown to keep the HTP from thermal-throttling.
        sleep 3
    done
fi
"""
        # Push the genie_bundle directory to the device. QDC stages the
        # extracted test package under /qdc/appium; AWS Device Farm and the
        # local backend point this at their own staging root instead.
        host_artifact_root = os.environ.get("QAIHM_HOST_ARTIFACT_ROOT", "/qdc/appium")
        subprocess.run(
            ["adb", "push", f"{host_artifact_root}/genie_bundle/", "/data/local/tmp"],
            capture_output=True,
            text=True,
            check=True,
        )

        # Run the shell script on the device. adb shell does not propagate the
        # remote exit code, so on-device failures can't be detected here; the
        # output-existence check below is what catches them.
        proc = subprocess.run(
            ["adb", "shell", "sh", "-c", genie_script],
            capture_output=True,
            text=True,
            check=True,  # only catches adb-side failures, not on-device ones
        )

        # Since adb shell hides the on-device exit code, confirm the script
        # actually produced its outputs. A green pytest with no genie.log was
        # the failure mode on QDC job 613912.
        expected = ["/data/local/tmp/<<DEVICE_LOGS_DIR>>/genie.log"] + [
            f"/data/local/tmp/<<DEVICE_LOGS_DIR>>/profile{i}.json"
            for i in range(num_trials)
        ]
        ls = subprocess.run(
            ["adb", "shell", "ls", "-l", *expected],
            check=False,
            capture_output=True,
            text=True,
        )
        if ls.returncode != 0:
            pytest.fail(
                "Expected on-device outputs are missing — the genie script "
                "likely failed on device.\n"
                f"--- ls stdout ---\n{ls.stdout}\n--- ls stderr ---\n{ls.stderr}\n"
                f"--- script stdout ---\n{proc.stdout}\n"
                f"--- script stderr ---\n{proc.stderr}"
            )


if __name__ == "__main__":
    # Invoke Pytest on this file
    sys.exit(pytest.main(["-s", "--junitxml=results.xml", os.path.realpath(__file__)]))
