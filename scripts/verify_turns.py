"""Decode both turn-stress exports and verify audio against the uncut source.

    runtime/python/python.exe -B scripts/verify_turns.py
    runtime/python/python.exe -B scripts/verify_turns.py --available
    runtime/python/python.exe -B scripts/verify_turns.py --cuts 9-17 25-32 33-43 73-78

--available checks existing exports while rendering is in progress. With
--cuts, also compare highlights against those original source intervals.
"""
import argparse
from contextlib import ExitStack, contextmanager
from io import BytesIO
import json
from unittest.mock import patch

import cv2

from algorithms.video import engine
from configs import local
from scripts.check_screening import FPS, RATE, SAMPLE_BYTES, _pcm, compare_audio


OUT = local.OUT / "turn-stress"
WORK = local.CACHE / "temp/turns"
PANELS = (("before", 28), ("after", 652))


@contextmanager
def reference_pcm(source):
    # The video engine normally accepts video containers only. Restrict
    # just this decoder to WAV when opening the fixed original AMI recording.
    with ExitStack() as stack:
        if source in (WORK/"ami/ES2003a/mix.wav",local.CACHE/"temp/blind/source/mix.wav"):
            with patch.object(engine, "_FORMATS", "wav"):
                stream = stack.enter_context(_pcm(source))
        else:
            stream = stack.enter_context(_pcm(source))
        yield stream


def signature(image):
    return cv2.resize(image, (80, 54), interpolation=cv2.INTER_AREA)


def panel(image, left, size):
    """Recover the visible rectangle inside FFmpeg's 600 by 480 YUV420 pad."""
    w, h = size
    fw = 2 * (min(600, round(480*w/h)) // 2)
    fh = 2 * (min(480, round(600*h/w)) // 2)
    x = left + 2 * ((600-fw) // 4)
    y = 116 + 2 * ((480-fh) // 4)
    return signature(image[y:y+fh, x:x+fw])


def decode(path, expected, samples, source_sizes):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        if not cap.isOpened():
            raise ValueError(f"无法读取 {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,
                                                   cv2.CAP_PROP_FRAME_HEIGHT))
        side_by_side = path.stem in ("comparison", "highlights")
        if side_by_side and (width, height) != (1280, 720):
            raise ValueError(f"{path} 并排画面尺寸错误")
        n = 0
        frames = {}
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if n in samples:
                if path.stem == "comparison":
                    frames[n] = {name: panel(image, x, source_sizes[name]) for name, x in PANELS}
                else:
                    frames[n] = signature(image)
            n += 1
    finally:
        cap.release()
    target = reported if expected is None else expected
    return dict(ok=n == target == reported and n > 0 and abs(fps-FPS) < .001,
                decoded_frames=n, expected_frames=target, reported_frames=reported,
                width=width, height=height, fps=fps, duration=round(n/fps, 6) if fps else None), frames


def verify_panels(frames, samples):
    """Count only visually distinct pairs as evidence of the left/right order."""
    def mae(a, b):
        return float(cv2.absdiff(a, b).mean())

    checked = distinct = 0
    failures = []
    worst = dict(before=0., after=0.)
    for n in sorted(samples):
        if any(n not in f for f in frames.values()):
            failures.append(dict(frame=n, reason="missing"))
            continue
        checked += 1
        left, right = frames["before"][n], frames["after"][n]
        images = frames["comparison"][n]
        a, b = mae(images["before"], left), mae(images["after"], right)
        worst["before"] = max(worst["before"], a)
        worst["after"] = max(worst["after"], b)
        different = mae(left, right) > 8.
        distinct += int(different)
        wrong_order = different and (a >= mae(images["before"], right)
                                     or b >= mae(images["after"], left))
        if max(a, b) > 8. or wrong_order:
            failures.append(dict(frame=n, left_mae=round(a, 3), right_mae=round(b, 3),
                                 wrong_order=wrong_order))
    return dict(ok=bool(checked and distinct and not failures), left="before", right="after",
                checked_pairs=checked, distinct_pairs=distinct, sample_step_frames=FPS//2,
                worst_mae={name: round(value, 3) for name, value in worst.items()},
                max_allowed_mae=8., mismatches=len(failures), first_mismatches=failures[:10])


def highlight_audio(path, source, n, cuts):
    count = n * (RATE//FPS)
    with _pcm(path) as actual:
        if cuts:
            with reference_pcm(source) as sound:
                ref = sound.read()
            pieces = [ref[round(a*RATE)*SAMPLE_BYTES:round(b*RATE)*SAMPLE_BYTES] for a, b in cuts]
            audio = compare_audio(BytesIO(b"".join(pieces)), actual, count)
            audio["source_intervals"] = cuts
            audio["ok"] &= sum(map(len, pieces)) == count*SAMPLE_BYTES
            return audio
        decoded = sum(len(block) for block in iter(lambda: actual.read(65536), b""))//SAMPLE_BYTES
        return dict(ok=count <= decoded < count+1024, status="duration_only",
                    sample_rate=RATE, expected_samples=count, decoded_samples=decoded)


def verify(root, source, expected, available, cuts):
    names = ["before", "after", "comparison"]
    if root in (OUT,local.OUT/"blind-stress",local.OUT/"blind-stress/online",local.OUT/"blind-stress/online/detail"):
        names.append("highlights")
    missing = [name for name in names if not (root/(name+".mp4")).is_file()]
    samples = set(range(0, expected, FPS//2)) | {expected-1}
    report = dict(reference=source.relative_to(local.ROOT).as_posix(), missing=missing)
    frames, sizes = {}, {}
    passed = True
    for name in names:
        if name in missing:
            continue
        path = root/(name+".mp4")
        highlight = name == "highlights"
        if name == "comparison" and len(sizes) < 2:
            raise ValueError("比对左右画面需要两份单片")
        info, stills = decode(path, None if highlight else expected,
                              set() if highlight else samples, sizes)
        if highlight:
            audio = highlight_audio(path, source, info["decoded_frames"], cuts)
        else:
            frames[name] = stills
            sizes[name] = info["width"], info["height"]
            with reference_pcm(source) as reference, _pcm(path) as actual:
                audio = compare_audio(reference, actual, expected*(RATE//FPS))
        info["original_audio" if not highlight or cuts else "audio"] = audio
        info["ok"] &= audio["ok"]
        if name == "comparison":
            info["panels"] = verify_panels(frames, samples)
            info["ok"] &= info["panels"]["ok"]
        report[name] = info
        passed &= info["ok"]
        print(root.name, name, info["decoded_frames"], audio["status"],
              audio.get("windows"), audio.get("quiet_windows"), info.get("panels", ""),
              "ok" if info["ok"] else "FAILED", flush=True)
    report["ok"] = passed and not missing
    if root.is_dir():
        (root/"validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                       allow_nan=False)+"\n", encoding="utf8")
    if missing:
        print(root.name, "missing", missing, flush=True)
    return report["ok"] or (available and passed and len(missing) < len(names))


def interval(value):
    a, b = map(float, value.split("-"))
    if not 0 <= a < b <= 80:
        raise argparse.ArgumentTypeError("重点版片段须在原片 0 至 80 秒之间")
    return a, b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available", action="store_true")
    parser.add_argument("--cuts", type=interval, nargs="+", metavar="START-END")
    opts = parser.parse_args()
    cv2.setNumThreads(1)
    main_ok = verify(OUT, WORK/"ami/ES2003a/mix.wav", 2400, opts.available, opts.cuts)
    studio_ok = verify(OUT/"studio", WORK/"studio/raw/A.mp4", 2520, opts.available, None)
    raise SystemExit(0 if main_ok and studio_ok else 1)
