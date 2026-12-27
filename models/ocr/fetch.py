"""Install or verify the two pinned PP-OCRv4 models, their dictionary and licenses."""
from __future__ import annotations

import argparse
import hashlib
from http.client import HTTPException
from io import BytesIO
from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile


FOLDER = Path(__file__).resolve().parent
DET = "ch_PP-OCRv4_det_infer.onnx"
REC = "ch_PP-OCRv4_rec_infer.onnx"
DICT = "characters.txt"
WHEEL = ("packages/ba/12/1e5497183bdbe782dbb91bad1d0d2297dba4d2831b2652657f7517bfc6df/"
         "rapidocr_onnxruntime-1.4.4-py3-none-any.whl")
WHEEL_SHA = "971d7d5f223a7a808662229df1ef69893809d8457d834e6373d3854bc1782cbf"
LICENSES = {
    "LICENSE-RapidOCR.txt": "RapidAI/RapidOCR@main",
    "LICENSE-PaddleOCR.txt": "PaddlePaddle/PaddleOCR@v2.7.3",
}
FILES = {
    DET: "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9",
    REC: "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b",
    DICT: "28b2362ad4ab2dc38769aa72feb535e3a9ddb3fd2a7585a05920e6393b1dc7f7",
    "LICENSE-RapidOCR.txt": "3e0af25fdd06aa9586ae97adb00ea927ebe5a3805ac77d2d3a81ce5f55693333",
    "LICENSE-PaddleOCR.txt": "ff6311c56c1b22c9209c96cc8afc16da91c24ee55a15e14ebc46fe1960dbd856",
}


def verified(name):
    path = FOLDER / name
    if not path.is_file() or path.is_symlink():
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest() == FILES[name]


def _download(urls, digest):
    for url in urls:
        print("Fetching:",url,flush=True)
        try:
            with urlopen(url,timeout=40) as response:
                data = response.read(20_000_001)
            if len(data)>20_000_000 or hashlib.sha256(data).hexdigest()!=digest:
                raise ValueError("Download does not match pinned SHA-256")
            return data
        except (ValueError, OSError, HTTPException) as exc:
            print(exc,file=sys.stderr)
    raise RuntimeError("Failed to download the verified OCR files")


def _save(name, data):
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise ValueError("Unexpected OCR asset: "+name)
    with tempfile.NamedTemporaryFile(dir=FOLDER, delete=False, suffix=".part") as handle:
        tmp = Path(handle.name)
    try:
        tmp.write_bytes(data)
        tmp.replace(FOLDER/name)
    finally:
        tmp.unlink(missing_ok=True)


def install():
    if not all(verified(name) for name in (DET,REC)):
        urls = [f"https://{base}/{WHEEL}" for base in
                ("files.pythonhosted.org","pypi.tuna.tsinghua.edu.cn","mirrors.aliyun.com/pypi")]
        # Read just the model files. Do not install or execute anything in the wheel.
        with ZipFile(BytesIO(_download(urls,WHEEL_SHA))) as wheel:
            for name in (DET, REC):
                _save(name, wheel.read("rapidocr_onnxruntime/models/"+name))
    if not verified(DICT):
        # The last metadata value in this pinned recognition graph is 26,249 bytes
        # of newline-separated UTF-8 CTC characters. Verify the extracted bytes too.
        _save(DICT, (FOLDER/REC).read_bytes()[-26249:])
    for name, repo in LICENSES.items():
        if not verified(name):
            urls = [f"https://raw.githubusercontent.com/{repo.replace('@','/')}/LICENSE",
                    f"https://cdn.jsdelivr.net/gh/{repo}/LICENSE"]
            _save(name, _download(urls,FILES[name]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Only verify local files, offline")
    if not parser.parse_args().check:
        install()
    ok = True
    for name in FILES:
        valid = verified(name)
        print("Verified:" if valid else "Missing or invalid:",name)
        ok &= valid
    return 0 if ok else 1


if __name__=="__main__":
    raise SystemExit(main())
