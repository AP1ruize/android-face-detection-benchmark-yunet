import base64
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("runner", Path(__file__).with_name("run_benchmark.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def test_upload_order_result_and_digests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, image, output = root / "model.onnx", root / "photo.png", root / "result.json"
            model.write_bytes(b"model")
            image.write_bytes(b"image")
            calls = []
            def fake_run(command, **kwargs):
                calls.append((command, kwargs.get("input")))
                if "sha256sum" in command:
                    content = b"model" if command[-1].endswith("yunet.onnx") else b"image"
                    result = (hashlib.sha256(content).hexdigest() + "  " + command[-1]).encode()
                else:
                    result = b'{"status":"complete","mode":"native2x","samples":[]}' if "exec-out" in command else b""
                return subprocess.CompletedProcess(command, 0, result, b"")
            arguments = ["run_benchmark.py", "--serial", "test-serial", "--model", str(model),
                         "--input", str(image), "--mode", "native2x", "--output", str(output)]
            with patch.object(sys, "argv", arguments), patch.object(runner.subprocess, "run", side_effect=fake_run), contextlib.redirect_stdout(io.StringIO()):
                runner.main()
            commands = [call[0] for call in calls]
            self.assertIn("force-stop", commands[0])
            self.assertIn("mkdir", commands[1])
            self.assertIn("rm", commands[2])
            self.assertEqual([body for _, body in calls if body is not None], [base64.b64encode(b"model"), base64.b64encode(b"image")])
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["host_input"]["model_sha256"], hashlib.sha256(b"model").hexdigest())
            self.assertEqual(result["host_input"]["input_sha256"], hashlib.sha256(b"image").hexdigest())

    def test_mismatched_device_hash_stops_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, output = root / "model.onnx", root / "result.json"
            model.write_bytes(b"binary\x1adata")
            calls = []
            def fake_run(command, **kwargs):
                calls.append(command)
                result = b"0" * 64 + b"  files/yunet.onnx" if "sha256sum" in command else b""
                return subprocess.CompletedProcess(command, 0, result, b"")
            arguments = ["runner", "--serial", "s", "--mode", "java", "--model", str(model), "--output", str(output)]
            with patch.object(sys, "argv", arguments), patch.object(runner.subprocess, "run", side_effect=fake_run):
                with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                    runner.main()
            self.assertFalse(any("start" in command for command in calls))
            self.assertFalse(output.exists())

    def test_control_needs_no_model(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            def fake_run(command, **kwargs):
                result = b'{"status":"complete","mode":"control"}' if "exec-out" in command else b""
                return subprocess.CompletedProcess(command, 0, result, b"")
            with patch.object(sys, "argv", ["runner", "--serial", "s", "--mode", "control", "--output", str(output)]), patch.object(runner.subprocess, "run", side_effect=fake_run), contextlib.redirect_stdout(io.StringIO()):
                runner.main()
            self.assertIsNone(json.loads(output.read_text(encoding="utf-8"))["host_input"]["model_sha256"])

    def test_optional_thermal_numeric_only_and_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            counts = {"battery": 0, "thermalservice": 0}
            def fake_run(command, **kwargs):
                if "dumpsys" in command:
                    service = command[-1]
                    counts[service] += 1
                    if counts[service] == 2 and service == "battery":
                        raise subprocess.TimeoutExpired(command, 10)
                    if counts[service] == 2:
                        return subprocess.CompletedProcess(command, 1, b"private data", b"denied")
                    content = b"temperature: 315\nserial: private\n" if service == "battery" else b"Thermal Status: 2\nprivate sensor names"
                    return subprocess.CompletedProcess(command, 0, content, b"")
                result = b'{"status":"complete","mode":"control"}' if "exec-out" in command else b""
                return subprocess.CompletedProcess(command, 0, result, b"")
            arguments = ["runner", "--serial", "s", "--mode", "control", "--thermal", "--output", str(output)]
            with patch.object(sys, "argv", arguments), patch.object(runner.subprocess, "run", side_effect=fake_run), contextlib.redirect_stdout(io.StringIO()):
                runner.main()
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["thermal"], {"before": {"battery_c": 31.5, "thermal_status": 2},
                                                  "after": {"battery_c": None, "thermal_status": None}})
            self.assertNotIn("private", output.read_text(encoding="utf-8"))

    def test_wrong_mode_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            def fake_run(command, **kwargs):
                result = b'{"status":"complete","mode":"java"}' if "exec-out" in command else b""
                return subprocess.CompletedProcess(command, 0, result, b"")
            with patch.object(sys, "argv", ["runner", "--serial", "s", "--mode", "control", "--output", str(output)]), patch.object(runner.subprocess, "run", side_effect=fake_run):
                with self.assertRaisesRegex(RuntimeError, "mode"):
                    runner.main()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
