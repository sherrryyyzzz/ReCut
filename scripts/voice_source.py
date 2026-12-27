"""Post-freeze AMI discovery. No planner or rendered output is used for selection.

A single pass commits the list using public annotations and a fixed order. Each
recording is attempted in order. The first fully verified raw excerpt is the
only one published for editing. Nothing imported here triggers network access.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from threading import Lock
import time
from unittest.mock import patch
import wave
from xml.etree import ElementTree as ET
from zipfile import ZipFile
from zlib import crc32

from scripts import independent_select as ref
from scripts import independent_media as media
from scripts.blind_source import NAMES, require, save, original
from scripts.score_turns import score
from scripts.voice_lock import WORK, OUT, RULE, stamp, digest, verify

EXCLUDED = ref.EXCLUDED | {"IS1008"}
OFFSETS = range(0, 297, 8)
SITES = ("ES", "IS", "TS")
PROBE_DELAYS = (0, 10, 30)
TRANSFER_DELAYS = (0, 10, 25, 40, 60, 90, 120)
PENDING = WORK/"pending.json"
SOURCE = WORK/"source"
EVENT_LOCK = Lock()


def _eligible(labels, minimum):
    if any(labels["solo"][p] <= 0 for p in ref.SEATS):
        return None
    if not minimum:
        return ref.SEATS[0]
    if len(labels["gestures"]) < minimum:
        return None
    for blocked in ref.SEATS:
        if score(labels, dict(timeline=[], blocked=blocked))["reaction_total"] >= minimum:
            return blocked
    return None


def eligible(labels):
    """First permitted blocked seat, preferring >=2 eligible listener actions."""
    return _eligible(labels, 2) or _eligible(labels, 0)


def _search(load):
    with patch.object(ref, "EXCLUDED", EXCLUDED):
        entries = ref.meetings(load("corpusResources/meetings.xml"))
    names = sorted(entries, key=lambda m: (SITES.index(m[:2]), m))
    tracks = {}
    fallback = {}
    for offset in OFFSETS:
        for name in names:
            agents, duration = entries[name]
            if duration and offset + ref.SECONDS > duration:
                continue
            if name not in tracks:
                tracks[name] = ref._tracks(load, name, OFFSETS[-1] + ref.SECONDS)
            if tracks[name] is None:
                continue
            data = ref.excerpt(name, agents, tracks[name], offset)
            if _eligible(data, 0) is None:
                continue
            blocked = _eligible(data, 2)
            if blocked:
                tracks[name] = None
                fallback.pop(name, None)
                yield data, blocked, 2
            elif name not in fallback:
                fallback[name] = (data, ref.SEATS[0], 0)
    yield from fallback.values()


def draw(lock):
    """Keep only timings, camera IDs and annotations for independent scoring."""
    require(RULE["seconds"] == ref.SECONDS, "Wrong run duration")
    path = WORK/"candidates.json"
    proof = OUT/"candidate-proof.json"
    if not proof.exists():
        require(not (WORK/"selection.json").exists(), "Already selected")
        OUT.mkdir(parents=True, exist_ok=True)
        (WORK/"refs").mkdir(exist_ok=True)
        index = ref.SRC.parent.parent/"amicheck/central.zip"
        candidates = []
        with ZipFile(index) as manifest:
            files = set(manifest.namelist())
            def load(name):
                xml = ref.SRC/Path(name).name
                if name not in files or not xml.is_file():
                    return None
                raw = xml.read_bytes()
                require(crc32(raw) == manifest.getinfo(name).CRC, "XML checksum mismatch")
                return ET.fromstring(raw)
            for data, blocked, minimum in _search(load):
                mid, start = data["meeting"], data["origin"]
                record = WORK/"refs"/f"{mid}-{start}.json"
                ref.save(record, data)
                candidates.append(dict(meeting=mid, start=start, end=start+ref.SECONDS,
                    seconds=ref.SECONDS, blocked=blocked, camera=data["camera"], freeze=lock,
                    reference=record.relative_to(WORK).as_posix(), sha256=digest(record),
                    minimum_listener_actions=minimum))
        require(candidates, "No eligible meeting with cached AMI annotations")
        ref.save(path, candidates)
        ref.save(proof, dict(freeze=lock, recorded=stamp(), selector=digest(Path(__file__)),
                 sha256=digest(path), archive_index=digest(index), site_order=SITES,
                 excluded=sorted(EXCLUDED), start=OFFSETS[0], stop=OFFSETS[-1], step=OFFSETS.step,
                 ordering="listener minimum 2 then 0; start, site, ID, blocked seat A-D",
                 n=len(candidates)))
    info = ref.read(proof)
    require(info["freeze"] == lock and info["sha256"] == digest(path)
            and info["selector"] == digest(Path(__file__)), "Candidate list or selector changed")
    return ref.read(path)


def _write_event(**data):
    line = json.dumps(dict(at=stamp(), **data))
    with EVENT_LOCK, (WORK/"acquisition.jsonl").open("a", encoding="utf8") as fp:
        print(line, file=fp)
    print(line, flush=True)


def _retry(fn, name, delays):
    for i, delay in enumerate(delays):
        if delay:
            time.sleep(delay)
        try:
            return fn()
        except OSError as exc:
            _write_event(stream=name, attempt=i+1, error=str(exc))
            if "HTTP 404" in str(exc) or i+1 == len(delays):
                raise


def _acquire(row, rank, pool):
    """Probe before long transfers. Preserve and revalidate any resumable bytes."""
    mid = row["meeting"]
    folder = SOURCE
    request = dict(meeting=mid, interval_seconds=[row["start"], row["end"]],
                   interval_type="half-open", freeze=row["freeze"])
    order = ["mix"] + media.order(row)
    def probe(name):
        _retry(lambda: media.header(mid, name, row["end"]), name, PROBE_DELAYS)
    def fetch(name):
        marker = folder/(name+".json")
        if marker.exists():
            rec = ref.read(marker)
            dest = folder/(name+(".wav" if name=="mix" else ".avi"))
            require(rec["source"] == original(mid, name) and rec["seconds"] == row["seconds"]
                    and rec["sha256_output"] == digest(dest), "Previously verified file changed")
            return rec
        src = _retry(lambda: media.transfer(row, name), name, TRANSFER_DELAYS)
        return media.publish(src, folder, row, name)
    for func in (probe, fetch):
        futures = {name:pool.submit(func, name) for name in order}
        try:
            records = {k:f.result() for k,f in futures.items()}
        except BaseException:
            for f in futures.values():
                f.cancel()
            for f in futures.values():
                if not f.cancelled():
                    f.exception()
            raise
        if func is probe:
            # Commit before the first camera can be analysed. Only validated
            # files with a corresponding .json receipt are ready to ingest.
            if not PENDING.exists():
                save(PENDING, dict(row, selected=stamp(), rank=rank))
            current = ref.read(PENDING)
            require(current == dict(row, selected=current["selected"], rank=rank),
                    "Pending selection changed")
            folder.mkdir(parents=True, exist_ok=True)
            ref.save(folder/"request.json", request)
            _write_event(rank=rank, meeting=mid, probes="passed")
    streams = [records[name] for name in NAMES[1:]]
    require(len({v["sha256_output"] for v in streams}) == 4, "Repeated camera")
    save(folder/"verified.json", dict(**request, video=streams, audio=records["mix"], ok=True))


def _publish(row, rank, lock):
    require(verify() == lock, "Frozen dependencies changed")
    require(row["sha256"] == digest(WORK/row["reference"]), "Reference changed")
    require(ref.read(SOURCE/"verified.json")["ok"], "No verified streams")
    proof = OUT/"selection-proof.json"
    path = WORK/"selection.json"
    selected = ref.read(PENDING)
    require(selected == dict(row, rank=rank, selected=selected["selected"]), "Different selection")
    ref.save(path, selected)
    ref.save(proof, dict(selection=selected, selection_sha=digest(path), recorded=selected["selected"],
             freeze=lock, sha256=selected["sha256"], selector=digest(Path(__file__)),
             acquisition_sha=digest(WORK/"acquisition.jsonl")))
    print(stamp(), "selected", rank, row["meeting"], "start", row["start"], "blocked",
          row["blocked"], "all streams verified", flush=True)


def run(sha, advance=False):
    lock = verify()
    require(sha == lock, "Use current freeze digest")
    rows = draw(lock)
    print(stamp(), len(rows), "eligible recordings", flush=True)
    state = WORK/"selection.json"
    if state.exists():
        selected = ref.read(state)
        rank = selected["rank"]
        return _publish(rows[rank-1], rank, lock)
    first = 1
    if PENDING.exists():
        selected = ref.read(PENDING)
        first = selected["rank"]
        require(selected == dict(rows[first-1], rank=first, selected=selected["selected"]),
                "Pending selection does not match list")
        if advance:
            # No switch after a verified source exists or if analysis has
            # produced any predictions. Keep the failed transfer and log.
            require(not (SOURCE/"verified.json").exists() and not (OUT/"before.json").exists()
                    and not (OUT/"after.json").exists(), "Cannot advance after success")
            history = (WORK/"acquisition.jsonl").read_text("utf8").splitlines()
            last = json.loads(history[-1])
            require(last.get("action") == "unavailable" and last.get("rank") == first,
                    "Advance only after a recorded raw-source failure")
            destination = WORK/"fetch"/selected["meeting"]
            if SOURCE.exists():
                SOURCE.rename(destination/"unavailable")
            PENDING.rename(destination/"failed-selection.json")
            first += 1
    while first <= len(rows) and (WORK/"fetch"/rows[first-1]["meeting"]/"failed-selection.json").exists():
        first += 1
    media.cv2.setNumThreads(1)
    with patch.object(media, "WORK", WORK), ThreadPoolExecutor(max_workers=4) as pool:
        for rank, row in enumerate(rows[first-1:], first):
            media.check(row, lock)
            _write_event(rank=rank, meeting=row["meeting"], action="attempt")
            try:
                _acquire(row, rank, pool)
            except (OSError, ValueError, wave.Error, EOFError, subprocess.SubprocessError) as exc:
                _write_event(rank=rank, meeting=row["meeting"], action="unavailable", error=str(exc))
                if PENDING.exists():
                    raise
                continue
            _write_event(rank=rank, meeting=row["meeting"], action="verified")
            return _publish(row, rank, lock)
    raise OSError("No complete five-stream recording could be obtained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--advance", action="store_true",
                        help="After a failed transfer, continue from the next candidate")
    args = parser.parse_args()
    run(args.freeze, args.advance)
