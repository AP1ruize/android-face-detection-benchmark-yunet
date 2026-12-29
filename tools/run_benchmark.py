"""Run the installed debug benchmark on an explicitly selected Android device.

This tool does not install an APK. Confirm device readiness before running it.
"""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

PACKAGE = "org.yunet.benchmark"
ACTIVITY = PACKAGE + "/.MainActivity"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True, help="adb device serial")
    parser.add_argument("--model", type=Path, help="local YuNet ONNX file; required except in control mode")
    parser.add_argument("--input", type=Path, help="optional PNG or JPEG input; default synthetic")
    parser.add_argument("--mode", choices=("java", "native", "java2x", "native2x", "cv", "control"), required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--thermal", action="store_true", help="sample battery temperature and Android thermal status before and after")
    parser.add_argument("--output", type=Path, required=True, help="new result JSON path")
    args = parser.parse_args()
    if args.warmup < 0 or args.rounds < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("warmup must be nonnegative; rounds and timeout must be positive")
    if args.mode != "control" and not args.model:
        parser.error("model is required except in control mode")
    if args.model and not args.model.is_file():
        parser.error("model file does not exist")
    if args.input and (not args.input.is_file() or args.input.suffix.lower() not in (".png", ".jpg", ".jpeg")):
        parser.error("input must be an existing PNG or JPEG file")
    if args.output.exists():
        parser.error("output already exists; choose a new path")

    model_data = args.model.read_bytes() if args.model else None
    input_data = args.input.read_bytes() if args.input else None
    base = ["adb", "-s", args.serial]

    def adb(*parts, data=None, check=True, timeout=30):
        proc = subprocess.run([*base, *parts], input=data, capture_output=True, timeout=timeout)
        if check and proc.returncode:
            raise RuntimeError(f"adb failed ({parts[0]}): {proc.stderr.decode(errors='replace').strip()}")
        return proc

    def copy_private(data, filename):
        # Filenames are fixed, never interpolated from a user-provided path.
        command = f"base64 -d > files/{filename}"
        adb("shell", "-T", "run-as", PACKAGE, "sh", "-c", f"'{command}'",
            data=base64.b64encode(data), timeout=120)
        digest = adb("shell", "run-as", PACKAGE, "sha256sum", f"files/{filename}").stdout.decode("ascii", errors="replace").split()
        if not digest or digest[0].lower() != hashlib.sha256(data).hexdigest():
            raise RuntimeError(f"SHA-256 mismatch after transferring {filename}")

    def thermal_sample():
        def read_dump(service):
            try:
                result = adb("shell", "dumpsys", service, check=False, timeout=10)
                return result.stdout.decode("utf-8", errors="replace") if result.returncode == 0 else ""
            except (OSError, subprocess.TimeoutExpired):
                return ""
        battery = re.search(r"^\s*temperature:\s*(-?\d+)\s*$", read_dump("battery"), re.MULTILINE | re.IGNORECASE)
        status = re.search(r"\bThermal Status:\s*(\d+)\b", read_dump("thermalservice"), re.IGNORECASE)
        return {"battery_c": int(battery.group(1)) / 10.0 if battery else None,
                "thermal_status": int(status.group(1)) if status else None}

    adb("shell", "am", "force-stop", PACKAGE)
    adb("shell", "run-as", PACKAGE, "mkdir", "-p", "files")
    adb("shell", "run-as", PACKAGE, "rm", "-f", "files/result.json")
    if model_data is not None:
        copy_private(model_data, "yunet.onnx")
    input_name = "synthetic"
    if input_data is not None:
        input_name = "input" + args.input.suffix.lower()
        copy_private(input_data, input_name)
    thermal_before = thermal_sample() if args.thermal else None
    launch = adb("shell", "am", "start", "-n", ACTIVITY, "--es", "mode", args.mode,
                 "--ei", "warmup", str(args.warmup), "--ei", "rounds", str(args.rounds),
                 "--es", "model", "yunet.onnx", "--es", "input", input_name)
    launch_text = launch.stdout.decode(errors="replace")
    if "Error:" in launch_text or "Exception" in launch_text:
        raise RuntimeError(f"Activity launch failed: {launch_text.strip()}")
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        read = adb("exec-out", "run-as", PACKAGE, "cat", "files/result.json", check=False)
        if read.returncode == 0:
            try:
                result = json.loads(read.stdout)
            except (UnicodeDecodeError, json.JSONDecodeError):
                result = None
            if isinstance(result, dict) and result.get("status") in ("complete", "error"):
                if result.get("mode") != args.mode:
                    raise RuntimeError("result mode does not match the requested mode")
                result["host_input"] = {
                    "model_sha256": hashlib.sha256(model_data).hexdigest() if model_data is not None else None,
                    "input_sha256": hashlib.sha256(input_data).hexdigest() if input_data is not None else None,
                    "input_kind": "file" if input_data is not None else "synthetic",
                }
                if args.thermal:
                    result["thermal"] = {"before": thermal_before, "after": thermal_sample()}
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("x", encoding="utf-8") as file:
                    json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
                    file.write("\n")
                if result["status"] == "error":
                    raise RuntimeError(f"benchmark reported an error; details saved to {args.output}")
                print(f"Saved {args.output}")
                return
        time.sleep(1)
    raise TimeoutError("benchmark did not produce a completed result before timeout")


if __name__ == "__main__":
    main()
