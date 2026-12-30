"""Run a previously installed, locally signed, non-debuggable benchmark APK.

The APK bundles input.jpg and yunet.onnx from the supplied --asset-dir.
Confirm device readiness before running this command.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time
import uuid

PACKAGE = "org.yunet.benchmark.localtest"
ACTIVITY = PACKAGE + "/org.yunet.benchmark.MainActivity"
RESULT = f"/sdcard/Android/data/{PACKAGE}/files/result.json"


def adb(serial, *args, check=True, timeout=30):
    process = subprocess.run(["adb", "-s", serial, *args], capture_output=True, timeout=timeout)
    if check and process.returncode:
        raise RuntimeError(f"adb {args[0]}: {process.stderr.decode(errors='replace').strip()}")
    return process


def thermal_sample(serial):
    def read(service):
        try:
            dump = adb(serial, "shell", "dumpsys", service, check=False, timeout=10)
            return dump.stdout.decode(errors="replace") if dump.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            return ""

    battery = re.search(r"^\s*temperature:\s*(-?\d+)\s*$", read("battery"), re.MULTILINE)
    status = re.search(r"\bThermal Status:\s*(\d+)\b", read("thermalservice"), re.IGNORECASE)
    return {"battery_c": int(battery[1]) / 10 if battery else None,
            "thermal_status": int(status[1]) if status else None}


def run(args):
    run_id = uuid.uuid4().hex
    adb(args.serial, "shell", "am", "force-stop", PACKAGE)
    launch = adb(args.serial, "shell", "am", "start", "-W", "-n", ACTIVITY,
                 "--es", "mode", args.mode, "--es", "run_id", run_id,
                 "--ei", "warmup", str(args.warmup), "--ei", "rounds", str(args.rounds))
    message = launch.stdout.decode(errors="replace")
    if "Status: ok" not in message:
        raise RuntimeError(f"Activity launch failed: {message.strip()}")
    deadline = time.monotonic() + args.timeout
    last_error = ""
    while time.monotonic() < deadline:
        read = adb(args.serial, "exec-out", "cat", RESULT, check=False)
        if read.returncode == 0:
            try:
                result = json.loads(read.stdout)
            except (UnicodeDecodeError, json.JSONDecodeError):
                result = None
            if isinstance(result, dict) and result.get("run_id") == run_id:
                if result.get("mode") != args.mode or result.get("status") not in ("complete", "error"):
                    raise RuntimeError("Unexpected benchmark result")
                return result
        else:
            last_error = read.stderr.decode(errors="replace").strip()
        time.sleep(1)
    raise TimeoutError(f"No result for this run at {RESULT}. {last_error}".strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("java", "native", "java2x", "native2x", "cv", "control"),
                        required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--thermal", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (0 <= args.warmup <= 100 and 1 <= args.rounds <= 1000):
        parser.error("Expected warmup 0–100 and rounds 1–1000")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Expected a positive timeout")
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    image = args.asset_dir / "input.jpg"
    model = args.asset_dir / "yunet.onnx"
    if not image.is_file() or not model.is_file():
        parser.error("Expected input.jpg and yunet.onnx in --asset-dir")
    if args.mode.endswith("2x"):
        import cv2

        pixels = cv2.imread(str(image))
        if pixels is None or pixels.shape[:2] != (640, 640):
            parser.error("2x modes require a 640x640 JPEG")
    expected = {
        "input_kind": "file",
        "input_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
    }
    before = thermal_sample(args.serial) if args.thermal else None
    result = run(args)
    if result["status"] == "complete":
        if result.get("host_input") != expected:
            raise RuntimeError("Installed APK assets differ from --asset-dir")
        rounds = 0 if args.mode == "control" else args.rounds
        if result.get("rounds") != rounds or len(result["samples"]) != rounds:
            raise RuntimeError("Unexpected number of samples")
    if args.thermal:
        result["thermal"] = {"before": before, "after": thermal_sample(args.serial)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    if result["status"] == "error":
        raise RuntimeError(f"Benchmark failed, see {args.output}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
