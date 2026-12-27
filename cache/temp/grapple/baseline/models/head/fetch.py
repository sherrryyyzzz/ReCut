"""Verify or repair the optional TinyLens head detector in this directory."""
import argparse
import hashlib
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


MODEL = Path(__file__).resolve().with_name("model.onnx")
URL = ("https://huggingface.co/tinylens/head-detector-small/resolve/"
       "c9ec90d7414daf7e2453577437ccd18dd392ae4d/onnx/model.onnx")
SIZE = 17_973_091
SHA256 = "8dffb3ac35dbad63bb6eabb574baab29b46ab2af7c526d4583d15975fe39cee7"


def verified(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != SIZE:
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == SHA256


def install():
    print("Fetching optional head detector...", flush=True)
    with NamedTemporaryFile(dir=MODEL.parent, suffix=".part", delete=False) as tmp:
        part = Path(tmp.name)
    try:
        with urlopen(URL, timeout=30) as response:
            part.write_bytes(response.read(SIZE + 1))
        if not verified(part):
            raise ValueError("Unexpected head model size or SHA-256")
        part.replace(MODEL)
    finally:
        part.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only check local files, offline.")
    check = parser.parse_args().check
    try:
        if not verified(MODEL):
            if check:
                print("Missing or invalid: models/head/model.onnx")
                return 1
            install()
    except (OSError, HTTPException, ValueError) as exc:
        print("Optional head model unavailable:", exc)
        return 1
    print("Verified: models/head/model.onnx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
