"""Open the paired CameraX app on one authorized Android Debug Bridge device."""
from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def open_app(apk: str, pairing_url: str) -> None:
    def log(message: str) -> None:
        print(f"[prism Android] {message}", file=sys.stderr, flush=True)

    adb = os.environ.get("PRISM_ADB") or shutil.which("adb")
    if not adb:
        sdk = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT")
        roots = [Path(sdk)] if sdk else []
        roots.extend([Path.home() / "Android" / "sdk", Path.home() / "Android" / "Sdk"])
        adb = next((str(root / "platform-tools/adb") for root in roots
                    if (root / "platform-tools/adb").is_file()), None)
    if not adb:
        log("ADB is unavailable. Open PrismXR on the phone and paste the pairing address.")
        return

    try:
        output = subprocess.run([adb, "devices"], capture_output=True, text=True, check=True, timeout=10).stdout
        devices = [fields[0] for line in output.splitlines() if len(fields := line.split()) == 2
                   and fields[1] == "device"]
        requested = os.environ.get("PRISM_ANDROID_SERIAL") or os.environ.get("ANDROID_SERIAL")
        if requested:
            devices = [serial for serial in devices if serial == requested]
        if not devices:
            log("No authorized phone connected. Open PrismXR on the phone and paste the pairing address.")
            return
        if len(devices) > 1:
            log("Multiple devices connected. Set PRISM_ANDROID_SERIAL to select one.")
            return
        command = [adb, "-s", devices[0]]
        if Path(apk).is_file():
            subprocess.run([*command, "install", "-r", apk], capture_output=True, text=True, check=True, timeout=45)
        intent = shlex.join(["am", "start", "-n", "com.prismxr.live/.MainActivity",
                             "--es", "prism_pairing_address", pairing_url])
        started = subprocess.run([*command, "shell", intent], capture_output=True, text=True, check=True, timeout=12)
        if "Error:" in started.stdout or "Error:" in started.stderr:
            log("PrismXR could not open. Install the debug APK and paste the pairing address manually.")
        else:
            log("PrismXR opened with the pairing address. Tap Connect on the phone.")
    except (OSError, subprocess.SubprocessError):
        log("ADB setup failed. Open PrismXR on the phone and paste the pairing address.")
