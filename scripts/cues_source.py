"""Select a held-out four-camera meeting after the short-reply director is frozen.

Use public AMI annotation timings to find challenges, never predicted speakers
or selected cuts. Keep one window per meeting. Acquire streams in that order
using the previous trial's range checks, resuming only the selected meeting.
"""
import argparse
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile
from zlib import crc32

from scripts import independent_select as ref, voice_source as transfer
from scripts.blind_source import require
from scripts.cues_lock import WORK, OUT, RULE, stamp, digest, verify
from scripts.judge_dialogue import judge
from scripts.score_turns import short_turns

EXCLUDED = ref.EXCLUDED | {"IS1001", "IS1008"}
SITES = ("ES", "IS", "TS")
OFFSETS = range(0, 297, 8)
PENDING = WORK / "pending.json"
SOURCE = WORK / "source"
LEVELS = (
    "consecutive brief replies including a <=15% solo speaker and >=2 listener actions",
    "consecutive brief replies and >=1 listener action",
    ">=2 brief replies and >=1 listener action",
    ">=1 listener action",
    "four solo speakers",
)


def priority(labels):
    """Return the best (level, withdrawn seat), None without four solo speakers."""
    solo = labels["solo"]
    if any(solo[s] <= 0 for s in ref.SEATS):
        return None
    # A withdrawn seat removes only that listener's own events. Running the
    # reference scorer once per window keeps the event definition identical.
    actions = judge(labels, [], None)["reaction_events"] if labels["gestures"] else []
    rare = {s for s in ref.SEATS if solo[s] <= sum(solo.values()) * .15 + 1.e-8}
    ranks = []
    for seat in ref.SEATS:
        events = sum(a["agent"] != seat for a in actions)
        brief = [t[0] for t in short_turns(labels, seat)]
        adjacent = ref.consecutive(labels, brief)
        if events >= 2 and any(s in rare for _, s in adjacent):
            return 1, seat
        if events and adjacent:
            level = 2
        elif events and len(brief) >= 2:
            level = 3
        elif events:
            level = 4
        else:
            level = 5
        ranks.append((level, seat))
    return min(ranks)


def eligible(labels):
    choice = priority(labels)
    return choice[1] if choice else None


def _search(load):
    with patch.object(ref, "EXCLUDED", EXCLUDED):
        entries = ref.meetings(load("corpusResources/meetings.xml"))
    best = []
    for name, (agents, duration) in entries.items():
        tracks = ref._tracks(load, name, OFFSETS[-1] + ref.SECONDS)
        if tracks is None:
            continue
        window = None
        for start in OFFSETS:
            if duration and start + ref.SECONDS > duration:
                break
            data = ref.excerpt(name, agents, tracks, start)
            candidate = priority(data)
            if candidate is None:
                continue
            level, seat = candidate
            if window is None or level < window[0]:
                window = (level, start, SITES.index(name[:2]), name, seat, data)
            if level == 1:
                break
        if window is not None:
            best.append(window)
    for level, _, _, _, seat, data in sorted(best):
        yield data, seat, level


def draw(lock):
    """Archive a checksum of the candidate order before any media request."""
    require(verify() == lock and RULE["seconds"] == ref.SECONDS, "Wrong frozen trial")
    path = WORK / "candidates.json"
    proof = OUT / "candidate-proof.json"
    if not proof.exists():
        require(not PENDING.exists() and not (WORK / "selection.json").exists(), "Already chosen")
        OUT.mkdir(parents=True, exist_ok=True)
        (WORK / "refs").mkdir(exist_ok=True)
        index = ref.SRC.parent.parent / "amicheck/central.zip"
        candidates = []
        with ZipFile(index) as manifest:
            files = set(manifest.namelist())
            def load(name):
                xml = ref.SRC / Path(name).name
                if name not in files or not xml.is_file():
                    return None
                raw = xml.read_bytes()
                require(crc32(raw) == manifest.getinfo(name).CRC, "XML checksum mismatch")
                return ET.fromstring(raw)

            for data, seat, level in _search(load):
                mid, start = data["meeting"], data["origin"]
                expected = [f"headGesture/{mid}.{s}.head.xml" for s in ref.SEATS]
                if any(name in files and not (ref.SRC / Path(name).name).is_file() for name in expected):
                    continue
                record = WORK / "refs" / f"{mid}-{start}.json"
                ref.save(record, data)
                candidates.append(dict(meeting=mid, start=start, end=start+ref.SECONDS,
                    seconds=ref.SECONDS, blocked=seat, camera=data["camera"], freeze=lock,
                    reference=record.relative_to(WORK).as_posix(), sha256=digest(record),
                    challenge_level=level))
        require(candidates, "No eligible meeting with complete cached AMI annotations")
        ref.save(path, candidates)
        ref.save(proof, dict(freeze=lock, recorded=stamp(), selector=digest(Path(__file__)),
                 sha256=digest(path), archive_index=digest(index), site_order=SITES,
                 excluded=sorted(EXCLUDED), start=OFFSETS[0], stop=OFFSETS[-1], step=OFFSETS.step,
                 levels=LEVELS, ordering="level, start, site, ID, blocked seat A-D; one window per ID",
                 n=len(candidates)))
    info = ref.read(proof)
    require(info["freeze"] == lock and info["sha256"] == digest(path)
            and info["selector"] == digest(Path(__file__)), "Candidate list or selector changed")
    return ref.read(path)


def _publish(row, rank, lock):
    require(verify() == lock, "Frozen dependencies changed")
    require(row["sha256"] == digest(WORK / row["reference"]), "Reference changed")
    receipt = ref.read(SOURCE / "verified.json")
    require(receipt["ok"] and receipt["meeting"] == row["meeting"] and receipt["freeze"] == lock
            and receipt["interval_seconds"] == [row["start"], row["end"]], "Different source")
    selected = ref.read(PENDING)
    require(selected == dict(row, rank=rank, selected=selected["selected"]), "Different selection")
    path = WORK / "selection.json"
    ref.save(path, selected)
    ref.save(OUT / "selection-proof.json", dict(selection=selected, selection_sha=digest(path),
             recorded=selected["selected"], freeze=lock, sha256=selected["sha256"],
             selector=digest(Path(__file__)), acquisition_sha=digest(WORK / "acquisition.jsonl")))
    print(stamp(), "verified", rank, row["meeting"], row["start"], row["blocked"], flush=True)


def run(sha, advance=False):
    # Only this process sees the new trial's directory and selection protocol.
    # The downloader probes all five headers, records a pending selection,
    # then verifies the camera frames and original PCM before publishing.
    with patch.multiple(transfer, WORK=WORK, OUT=OUT, SOURCE=SOURCE, PENDING=PENDING,
                        RULE=RULE, verify=verify, draw=draw, _publish=_publish):
        transfer.run(sha, advance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--advance", action="store_true",
                        help="Advance only after a logged source-transfer failure")
    args = parser.parse_args()
    run(args.freeze, args.advance)
