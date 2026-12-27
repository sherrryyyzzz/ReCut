"""Build the offline report from the published plans and two scan runs.

Run runtime/python/python.exe scripts/grapple_report.py after publishing run1
and completing the run2 scans. No video decoding or inference is performed.
"""
import hashlib
import json
import math
from pathlib import Path

from scripts.check_scene_masks import COUNT, FPS, HEIGHT, ROOT, SCREEN, WIDTH, _area, _coverage, _frames, score
from scripts.scene_report import SOURCES as PREVIOUS


OUT = ROOT / "data/output/grapple-stress"
RUNS = ROOT / "cache/temp/grapple/baseline/runs"
LABELS = Path(__file__).with_name("grapple_faces.json")
TARGETS = {"ring": "p1", "hold": "p2", "sport": "p2", "street": "p4", "blind": "p1"}
ORIGINALS = {s["id"]: s for s in PREVIOUS}
SOURCES = (
    dict(ORIGINALS["extra"], id="ring", target="开场中央偏左光头黑短裤选手，场边浅裤光头是助手"),
    {
        "id": "hold",
        "title": "白衣柔术",
        "target": "开场中央白色道服光头运动员",
        "author": "Ddanielcruzz",
        "license": "CC BY-SA 4.0",
        "source": "https://commons.wikimedia.org/wiki/File:Scissor_sweep.webm",
        "from": 2,
        "focus": 8.6,
    },
    ORIGINALS["sport"],
    ORIGINALS["street"],
    {
        "id": "blind",
        "title": "柔术课堂",
        "target": "开场左前景深蓝道服、黄色臂章的金发教练，离场约 13.57 秒后回来",
        "author": "Ahbeall",
        "license": "CC BY-SA 4.0",
        "source": "https://commons.wikimedia.org/wiki/File:Brazilian_Jiu-Jitsu_Demonstration.ogv",
        "from": 11.8,
        "focus": 18.3,
    },
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def close_contact(plan, labels):
    """Offset review, including approximate head centres when the face is hidden."""
    rows = []
    for n, boxes in _frames(plan):
        if str(n) not in labels:
            continue
        label = labels[str(n)]
        point = label["center"]
        hit = None
        if point is not None:
            x, y = point
            hit = any(a <= x < c and b <= y < d for a, b, c, d in boxes)
        target = _coverage(label["a"], boxes) if label["a"] else None
        full = _area(SCREEN, boxes) >= .95 * WIDTH * HEIGHT
        rows.append(dict(frame=n, target=target, center=hit, full=full))
    if not rows or len(rows) != len(labels):
        raise ValueError("Invalid sample times")
    faces = [r for r in rows if r["target"] is not None]
    heads = [r for r in rows if r["center"] is not None]
    return dict(visible=len(faces), miss=sum(r["target"] < .9 for r in faces),
                local=sum(r["target"] >= .9 and not r["full"] for r in faces),
                centers=len(heads), center_miss=sum(not r["center"] for r in heads),
                center_local=sum(r["center"] and not r["full"] for r in heads), events=rows)


def verify_render(check, case, version, shots):
    picture = check["picture"]
    if not (check["ok"] and check["project"] == case and check["mode"] == "mute"
            and check["duration_ok"] and check["shots"] == shots and check["audio"]["ok"]
            and picture["ok"] and picture["mismatches"] == picture["mosaic_mismatches"] == 0
            and picture["expected_frames"] == picture["decoded_frames"] == picture["checked_frames"] == COUNT
            and (picture["fps"], picture["width"], picture["height"]) == (FPS, WIDTH, HEIGHT)):
        raise ValueError(f"{case}/{version}: failed render verification")


def timings(case, version, copies):
    folder = OUT / case
    first = read(folder / f"{version}-timing.json")
    archive = folder / f"{version}-timing2.json"
    first_job = first["job"]
    second_job = {"run1": "run2", "final1": "final2"}[first_job]
    second_path = RUNS / second_job / version / case / "timing.json"
    if second_path.is_file():
        # Archive exactly the bytes we verified, only once all eight plans pass.
        copies[archive] = second_path.read_bytes()
        second = json.loads(copies[archive])
    else:
        # The published report remains reproducible after clearing the run cache.
        second = read(archive)
    for job, run in ((first_job, first), (second_job, second)):
        if (run["scene"], run["version"], run["job"]) != (case, version, job):
            raise ValueError(f"{case}/{version}: wrong timing record for {job}")
        # A scan-only run stops before selecting a target.
        if (job == first_job or "target" in run) and run.get("target") != TARGETS[case]:
            raise ValueError(f"{case}/{version}: wrong target in {job}")
        fields = ("scan", "plan", "export", "total") if job == first_job else ("scan",)
        if not all(math.isfinite(run[k]) and run[k] >= 0 for k in fields) or run["scan"] <= 0:
            raise ValueError(f"{case}/{version}: invalid timings for {job}")
    digest = hashlib.sha256((folder / "source.mp4").read_bytes()).hexdigest()
    if digest != first["sha256"] or first["sha256"] != second["sha256"]:
        raise ValueError(f"{case}/{version}: inputs differ between runs")
    if not math.isclose(first["scan"] + first["plan"] + first["export"], first["total"], abs_tol=1e-5):
        raise ValueError(f"{case}/{version}: inconsistent first-run total")
    elapsed = {k: first[k] for k in ("scan", "plan", "export", "total")}
    elapsed["median"] = (first["scan"] + second["scan"]) / 2
    return first["sha256"], elapsed


def main():
    labels = read(LABELS)
    report, scenes, copies = {}, [], {}
    for source in SOURCES:
        scene = dict(source)
        case = scene["id"]
        report[case] = {}
        hashes = set()
        for version in ("before", "after"):
            folder = OUT / case
            plan = read(folder / f"{version}.json")
            verify_render(read(folder / f"{version}-check.json"), case, version, len(plan))
            digest, elapsed = timings(case, version, copies)
            hashes.add(digest)
            record = score(plan, labels[case])
            record.update(elapsed)
            scene[version] = {k: v for k, v in record.items() if k != "events"}
            if case == "ring":
                record["extra"] = score(plan, labels["ring_extra"], offset=0)
            if case + "_dense" in labels:
                record["dense"] = close_contact(plan, labels[case + "_dense"])
            if case == "blind":
                frames = list(_frames(plan))
                # Manually marked source cuts, independent of editor intervals.
                record["away_frames_masked"] = [n for n, m in frames if m and (134 <= n < 541 or n >= 596)]
                record["return_frames_unmasked"] = [n for n, m in frames if not m and 541 <= n < 596]
            report[case][version] = record
        if len(hashes) != 1:
            raise ValueError(f"{case}: inputs differ between versions")
        scenes.append(scene)

    scores = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    stats = json.dumps(scenes, ensure_ascii=False, allow_nan=False)
    for path, contents in copies.items():
        path.write_bytes(contents)
    (OUT / "scores.json").write_text(scores + "\n", encoding="utf8")
    (OUT / "stats.js").write_text("window.SCENES=" + stats + ";\n", encoding="utf8")


if __name__ == "__main__":
    main()
