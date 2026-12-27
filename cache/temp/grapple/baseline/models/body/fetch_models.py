"""Retrieve and verify Open Model Zoo 2023.0 FP16 IR files in the local project."""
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
STORAGE = "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1"
LICENSE = "LICENSE-OMZ.txt"
# SHA-384 values from open_model_zoo tag 2023.0.0, models/intel/*/model.yml.
# The license digest pins the root LICENSE at the same tag.
FILES = {
    "person-detection-retail-0013.xml":
        "99ad3d4580a0123bef05ff77b6f46ccec16de974d1f5699fb94cd842e3242c6aa641f4977f9a5bb2f0fab42fe51cbb63",
    "person-detection-retail-0013.bin":
        "a67422e3b5ec76057651d2a0237eab862de00e968c7eef1e5f333849ae64f91900bcd30a23e1b7dbaa07313e358759b9",
    "person-reidentification-retail-0288.xml":
        "18814c6445b35224987bc44bcbdb47da6c3826e5da0b6aa00a88c06bf71491a8c4f42e1f62424c077cce46e76a41f7a2",
    "person-reidentification-retail-0288.bin":
        "0a5ca9d000ce63b078149a3aa3993cd6e92d52fdecf1ff58fbe717481c2043db348938c32fed964846817dc321825a4c",
    LICENSE:
        "16916dcd5f26e7c7690f2bd3a59f21b428013d38e4369d6995842e65c918ed2534ae70e0098649819ac0b3af5b58a53e",
}


def verified(path: Path, digest: str) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha384").hexdigest() == digest


def download(name: str, digest: str) -> None:
    urls = (f"{STORAGE}/{Path(name).stem}/FP16/{name}",)
    if name == LICENSE:
        urls = ("https://raw.githubusercontent.com/openvinotoolkit/open_model_zoo/2023.0.0/LICENSE",
                "https://cdn.jsdelivr.net/gh/openvinotoolkit/open_model_zoo@2023.0.0/LICENSE")
    with NamedTemporaryFile(dir=FOLDER, suffix=".part", delete=False) as stream:
        temp = Path(stream.name)
    try:
        curl = shutil.which("curl.exe")
        for url in urls:
            print("Fetching:", url, flush=True)
            try:
                if curl:
                    subprocess.run([curl, "-q", "--fail", "--silent", "--show-error", "--location",
                                    "--proto", "=https", "--connect-timeout", "15", "--max-time",
                                    "90", "--output", str(temp), url], check=True, timeout=100)
                else:
                    with urlopen(url, timeout=60) as source, temp.open("wb") as out:
                        shutil.copyfileobj(source, out)
                if not verified(temp, digest):
                    raise ValueError(f"Invalid SHA-384 for {name}. Check the upstream manifest.")
                temp.replace(FOLDER / name)
                return
            except (OSError, subprocess.SubprocessError, ValueError):
                if url == urls[-1]:
                    raise
    finally:
        temp.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify local files offline.")
    check_only = parser.parse_args().check
    ok = True
    for name, digest in FILES.items():
        if not verified(FOLDER / name, digest):
            if check_only:
                print("Missing or invalid:", name, file=sys.stderr)
                ok = False
                continue
            download(name, digest)
        print("Verified:", name)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
