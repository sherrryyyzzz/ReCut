"""Fetch the OpenCV Zoo weights and licenses. Idempotent, no global installs."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen


MODELS = Path(__file__).resolve().parent
FILES = {
    "face_detection_yunet_2023mar.onnx": (
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "face_recognition_sface_2021dec_int8.onnx": (
        "face_recognition_sface/face_recognition_sface_2021dec_int8.onnx",
        "2b0e941e6f16cc048c20aee0c8e31f569118f65d702914540f7bfdc14048d78a",
    ),
    "LICENSE-YuNet.txt": (
        "face_detection_yunet/LICENSE",
        "c83b8120c50ccbd4c4f96edf53141bdd566ebb8f8e9227e415326aa1b1aba958",
    ),
    "LICENSE-SFace.txt": (
        "face_recognition_sface/LICENSE",
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    ),
}


def verified(file: Path, digest: str) -> bool:
    if not file.is_file():
        return False
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def download(name: str, remote: str, digest: str) -> None:
    host = ("media.githubusercontent.com/media" if name.endswith(".onnx")
            else "raw.githubusercontent.com")
    url = f"https://{host}/opencv/opencv_zoo/main/models/{remote}"
    tmp = MODELS / (name + ".part")
    print("Fetching", url, flush=True)
    try:
        curl = shutil.which("curl.exe")
        if curl:
            subprocess.run([curl, "-q", "--fail", "--show-error", "--location",
                            "--proto", "=https", "--retry", "2", "--retry-all-errors",
                            "--connect-timeout", "20", "--max-time", "300",
                            "--output", str(tmp), url], check=True)
        else:
            with urlopen(url, timeout=60) as source, tmp.open("wb") as out:
                shutil.copyfileobj(source, out)
        if not verified(tmp, digest):
            raise ValueError(f"Invalid SHA-256 for {name}. Check OpenCV Zoo upstream.")
        tmp.replace(MODELS / name)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only verify existing files, offline.")
    check_only = parser.parse_args().check
    ok = True
    for name, (remote, digest) in FILES.items():
        if not verified(MODELS / name, digest):
            if check_only:
                print("Missing or invalid:", name, file=sys.stderr)
                ok = False
                continue
            download(name, remote, digest)
        print("Verified:", name)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
