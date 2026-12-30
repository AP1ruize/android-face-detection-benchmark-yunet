"""Download and verify the upstream OpenCV Zoo YuNet model."""
import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

URL = "https://huggingface.co/opencv/opencv_zoo/resolve/d4938dfc9d4ec5d098bfa33e98b3f3345a236586/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"

def download(output, retries=2, timeout=60):
    """Verify every attempt before atomically replacing the destination."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        with output.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() == SHA256:
                return
        raise FileExistsError(f"Refusing to replace existing unverified file: {output}")
    for attempt in range(retries + 1):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".yunet-", suffix=".part", delete=False) as stream:
                temporary = Path(stream.name)
                digest = hashlib.sha256()
                with urlopen(URL, timeout=timeout) as response:
                    while True:
                        chunk = response.read(65536)
                        if not chunk:
                            break
                        digest.update(chunk)
                        stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
            if digest.hexdigest() != SHA256:
                raise ValueError(f"SHA-256 mismatch: {digest.hexdigest()}")
            # A hard link creates the destination only if it does not already exist.
            os.link(temporary, output)
            return
        except (OSError, ValueError):
            if attempt == retries or output.exists():
                raise
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    if args.retries < 0 or args.timeout <= 0:
        parser.error("retries must be nonnegative and timeout positive")
    download(args.output, args.retries, args.timeout)
    print(f"Verified {SHA256}: {args.output}")

if __name__ == "__main__":
    main()
