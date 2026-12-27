"""Project-local, opaque PNG stickers. Only a style ID crosses the API."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import stat
import struct
import tempfile
import zlib

import cv2
import numpy as np

from configs.local import PROJECTS, ROOT


MAX_BYTES = 4 * 1024 * 1024
MAX_SIDE = 1024
_PNG = b"\x89PNG\r\n\x1a\n"
_INVALID = "请使用完整的 JPEG 或静态 PNG 图片"
_PATH_ERROR = "打码图片路径无效或文件不存在"


def _checked(path: Path, *, missing_ok=False):
    """Reject links, Windows junctions and noncanonical paths before opening."""
    try:
        info = path.lstat()
        if (stat.S_ISLNK(info.st_mode) or
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT or
                path.resolve(strict=True) != path.absolute()):
            raise ValueError(_PATH_ERROR)
        return info
    except FileNotFoundError:
        if missing_ok:
            return None
        raise ValueError(_PATH_ERROR) from None
    except (OSError, RuntimeError):
        raise ValueError(_PATH_ERROR) from None


def _project(pid: str) -> Path:
    if not isinstance(pid, str) or not re.fullmatch(r"demo|edge|sync|[0-9a-f]{16}", pid):
        raise ValueError("工程编号无效")
    folder = PROJECTS / pid
    if not stat.S_ISDIR(_checked(PROJECTS).st_mode) or not stat.S_ISDIR(_checked(folder).st_mode):
        raise ValueError("工程目录无效")
    return folder


def _folder(project: Path, *, create=False) -> Path:
    folder = project / "masks"
    info = _checked(folder, missing_ok=True)
    if info is None and create:
        try:
            folder.mkdir(exist_ok=True)
        except OSError:
            raise ValueError("无法创建打码图片目录") from None
        info = _checked(folder)
    if info is not None and not stat.S_ISDIR(info.st_mode):
        raise ValueError(_PATH_ERROR)
    return folder


def _dimensions(w, h):
    if not (1 <= w <= MAX_SIDE and 1 <= h <= MAX_SIDE):
        raise ValueError(f"打码图片的宽和高都须在 1 到 {MAX_SIDE} 像素之间")


def _png_pixels(data: bytes) -> bytes:
    """Keep only pixel-bearing chunks. In particular, never inflate a text/profile chunk."""
    pos, out = len(_PNG), bytearray(_PNG)
    if data[pos:pos+8] != b"\x00\x00\x00\rIHDR" or len(data) < 33:
        raise ValueError(_INVALID)
    _dimensions(*struct.unpack_from(">II", data, pos + 8))
    while pos + 12 <= len(data):
        size, tag = struct.unpack_from(">I4s", data, pos)
        end = pos + size + 12
        if end > len(data) or zlib.crc32(data[pos+4:end-4]) != struct.unpack_from(">I", data, end-4)[0]:
            raise ValueError(_INVALID)
        if tag == b"IEND":
            if size or end != len(data):
                raise ValueError(_INVALID)
            out.extend(data[pos:end])
            return bytes(out)
        if pos == 8 or tag in (b"PLTE", b"tRNS", b"IDAT"):
            out.extend(data[pos:end])
        elif not tag[0] & 32 or tag in (b"acTL", b"fcTL", b"fdAT"):
            raise ValueError(_INVALID)
        pos = end
    raise ValueError(_INVALID)


def _check_jpeg(data: bytes):
    """Read JPEG frame dimensions before invoking OpenCV, even with APP/EXIF headers."""
    pos = 2
    seen_frame = scanned = in_scan = False
    while pos < len(data):
        if in_scan:
            pos = data.find(b"\xff", pos)
            if pos < 0:
                break
        if data[pos] != 255:
            break
        while pos < len(data) and data[pos] == 255:
            pos += 1
        if pos >= len(data):
            break
        marker = data[pos]
        pos += 1
        if in_scan and (marker == 0 or 0xD0 <= marker <= 0xD7):
            continue  # Escaped byte or restart marker inside compressed data.
        if marker == 0xD9:
            if scanned and pos == len(data):
                return
            break
        size = int.from_bytes(data[pos:pos+2], "big")
        if size < 2 or pos + size > len(data):
            break
        in_scan = marker == 0xDA
        if marker in (0xC0, 0xC1, 0xC2):
            if seen_frame or size < 8:
                break
            h, w = struct.unpack_from(">HH", data, pos + 3)
            _dimensions(w, h)
            seen_frame = True
        elif in_scan:
            if not seen_frame:
                break
            scanned = True
        elif marker not in (0xC4, 0xDB, 0xDD, 0xFE) and not 0xE0 <= marker <= 0xEF:
            break
        pos += size
    raise ValueError(_INVALID)


def _opaque_png(raw: bytes) -> bytes:
    if not isinstance(raw, bytes) or not raw:
        raise ValueError(_INVALID)
    if len(raw) > MAX_BYTES:
        raise ValueError("打码图片最大为 4 MiB")
    if raw.startswith(_PNG):
        raw, mode = _png_pixels(raw), cv2.IMREAD_UNCHANGED
    elif raw.startswith(b"\xff\xd8"):
        _check_jpeg(raw)
        mode = cv2.IMREAD_COLOR  # Honor the phone's JPEG orientation before stripping metadata.
    else:
        raise ValueError(_INVALID)
    try:
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), mode)
        if image is None:
            raise ValueError(_INVALID)
        _dimensions(image.shape[1], image.shape[0])
        if image.dtype == np.uint16:
            image = ((image.astype(np.uint32) + 128) // 257).astype(np.uint8)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            # Hidden RGB must not leak through transparent stickers. OpenCV is BGR.
            alpha = image[:, :, 3:].astype(np.uint16)
            bg = np.array([0x22, 0x19, 0x17], dtype=np.uint16)
            image = ((image[:, :, :3] * alpha + bg * (255-alpha) + 127) // 255).astype(np.uint8)
        ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 5])
        if not ok:
            raise ValueError(_INVALID)
        return png.tobytes()
    except cv2.error:
        raise ValueError(_INVALID) from None


def _id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:32]


def _verify(path: Path, key: str | None) -> Path:
    info = _checked(path)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 33 <= info.st_size <= MAX_BYTES:
        raise ValueError(_PATH_ERROR)
    try:
        with path.open("rb") as stream:
            data = stream.read(MAX_BYTES + 1)
    except OSError:
        raise ValueError(_PATH_ERROR) from None
    if (len(data) != info.st_size or not data.startswith(_PNG + b"\x00\x00\x00\rIHDR")
            or data[24:26] != b"\x08\x02" or (key and _id(data) != key)):
        raise ValueError("打码图片已改变，请重新上传或选择图片")
    _dimensions(*struct.unpack_from(">II", data, 16))
    return path.resolve()


def image_path(pid: str, style: str) -> Path:
    if isinstance(style, str) and style in ("smile", "kitten"):
        folder = ROOT / "frontend" / "masks"
        _checked(folder)
        return _verify(folder / (style + ".png"), None)
    if not isinstance(style, str) or not re.fullmatch(r"image:[0-9a-f]{32}", style):
        raise ValueError("打码图片编号无效")
    key = style[6:]
    return _verify(_folder(_project(pid)) / (key + ".png"), key)


def store_image(pid: str, raw_bytes: bytes) -> str:
    project = _project(pid)
    data = _opaque_png(raw_bytes)
    key = _id(data)
    folder = _folder(project, create=True)
    path = folder / (key + ".png")
    temp = None
    try:
        if _checked(path, missing_ok=True) is not None:
            _verify(path, key)
            os.utime(path, None)
        else:
            with tempfile.NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as stream:
                temp = Path(stream.name)
                stream.write(data)
            temp.replace(path)
    except OSError:
        raise ValueError("无法保存打码图片，请检查可用空间和目录权限") from None
    finally:
        if temp:
            temp.unlink(missing_ok=True)
    return "image:" + key


def recent(pid: str) -> list[str]:
    folder = _folder(_project(pid))
    entries = []
    try:
        for path in folder.iterdir():
            if re.fullmatch(r"[0-9a-f]{32}\.png", path.name):
                try:
                    entries.append((_checked(path).st_mtime_ns, path.stem))
                except ValueError:
                    continue
    except FileNotFoundError:
        return []
    except OSError:
        raise ValueError("无法读取打码图片目录") from None
    result = []
    for _, key in sorted(entries, reverse=True):
        try:
            _verify(folder / (key + ".png"), key)
        except ValueError:
            continue
        result.append("image:" + key)
        if len(result) == 8:
            break
    return result
