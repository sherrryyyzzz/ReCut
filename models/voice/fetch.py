"""Install or verify the offline ReCut speaker matcher. Only writes to this folder."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

FOLDER = Path(__file__).resolve().parent
MODEL = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
# GitHub asset 766772457, published sha256 from the sherpa-onnx release API.
FILES = {
    MODEL: (
        "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/" + MODEL,
    ),
    "LICENSE-3D-Speaker.txt": (
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        "https://raw.githubusercontent.com/modelscope/3D-Speaker/main/LICENSE",
    ),
}


def verified(path, digest):
    if not path.is_file() or path.is_symlink():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == digest


def fetch(name, digest, url):
    print("Fetching:", name, flush=True)
    with NamedTemporaryFile(dir=FOLDER, suffix=".part", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        curl = shutil.which("curl.exe")
        if curl:
            for attempt in range(3):
                result = subprocess.run([curl, "-q", "--fail", "--silent", "--show-error",
                                         "--location", "--proto", "=https", "--connect-timeout",
                                         "20", "--max-time", "360", "-C", "-", "-o", str(path), url],
                                        timeout=380)
                if not result.returncode:
                    break
                if attempt == 2:
                    result.check_returncode()
        else:
            with urlopen(url, timeout=90) as src, path.open("wb") as out:
                shutil.copyfileobj(src, out)
        if not verified(path, digest):
            raise ValueError(f"Invalid SHA-256 for {name}")
        path.replace(FOLDER / name)
    finally:
        path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify installed files offline.")
    check = parser.parse_args().check
    ok = True
    for name, (digest, url) in FILES.items():
        if not verified(FOLDER / name, digest):
            if check:
                print("Missing or invalid:", name, file=sys.stderr)
                ok = False
                continue
            fetch(name, digest, url)
        print("Verified:", name)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
