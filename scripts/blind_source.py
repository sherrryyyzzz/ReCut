"""Prepare a preselected AMI excerpt. No discovery, labels, or speaker mapping.

Network access requires an explicit --fetch and a meeting ID. Offline mode
uses existing prefixes only and removes its temporary decoded copies on exit.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time
import wave

import cv2
import imageio_ffmpeg


BASE = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"
WORK = Path(__file__).resolve().parents[1] / "cache/temp/blind"
FETCH = WORK / "fetch"
NAMES = ("mix", "Closeup1", "Closeup2", "Closeup3", "Closeup4")
FPS, RATE = 25, 16000
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def require(test, message):
    if not test:
        raise ValueError(message)


def save(path, value):
    pending = path.with_suffix(".json.part")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    pending.replace(path)


def original(meeting, name):
    if name == "mix":
        return f"{BASE}/{meeting}/audio/{meeting}.Mix-Headset.wav"
    return f"{BASE}/{meeting}/video/{meeting}.{name}.avi"


def u32(data, p):
    return struct.unpack_from("<I", data, p)[0]


def video_info(data):
    require(data[:4] == b"RIFF" and data[8:12] == b"AVI ", "Expected AVI")
    s, a = data.index(b"strh")+8, data.index(b"avih")+8
    require(data[s:s+4] == b"vids" and u32(data, a+24) == 1, "Expected isolated camera")
    fps = u32(data, s+24) / u32(data, s+20)
    require(fps == FPS and u32(data, s+28) == 0, "Unexpected camera clock")
    return dict(fourcc=data[s+4:s+8].decode("ascii"), fps=fps, frame_start=0,
                frames=u32(data, s+32), width=u32(data, a+32), height=u32(data, a+36))


def video_endpoints(data):
    """Offsets after whole packets only. A range response may end mid-frame."""
    if b"movi" not in data:
        return []
    p = data.index(b"movi")+4
    ends = []
    while p+8 <= len(data):
        tag = data[p:p+4]
        if tag == b"idx1":
            break
        size = u32(data, p+4)
        p += 8 + size + size % 2
        if p > len(data):
            break
        require(tag in (b"00dc", b"00db", b"JUNK"), f"Unexpected AVI chunk {tag!r}")
        if tag != b"JUNK":
            ends.append(p)
    return ends


def progress(data, audio):
    if not audio:
        return len(video_endpoints(data))/FPS
    start = data.find(b"data")
    return 0 if start < 0 else max(0, len(data)-start-8)/(2*RATE)


def transfer(url, path, seconds, amount):
    """One connection. Keep bytes only after checking the requested range."""
    audio = path.suffix == ".wav"
    # Leave decoder lookahead beyond the excerpt, never pad a short source.
    goal = seconds if audio else seconds + 8/FPS
    data = bytearray(path.read_bytes() if path.exists() else b"")
    if progress(data, audio) >= goal:
        return True
    start = len(data)
    # A typical low-resolution prefix fits in this range. Continue at
    # the last byte if motion makes the recording larger than usual.
    length = start + amount
    if audio:
        length = min(length, seconds*RATE*2 + 4096)
    require(start < length, f"Insufficient data in {path.name}")
    headers = path.with_suffix(path.suffix+".headers")
    args = ["curl", "--fail", "--silent", "--show-error", "--proto", "=https", "--limit-rate", "24K",
            "--max-time", "720", "--connect-timeout", "20", "--speed-time", "50",
            "--speed-limit", "512", "--range", f"{start}-{length-1}", "-D", str(headers), url]
    print(time.strftime("%H:%M:%S"), "request", url, "range", f"{start}-{length-1}", flush=True)
    last = -1
    with subprocess.Popen(args, stdout=subprocess.PIPE, creationflags=FLAGS) as proc:
        try:
            with path.open("ab") as dest:
                while block := proc.stdout.read(32768):
                    if len(data) == start:
                        h = response_headers(headers).lower()
                        require(f"content-range: bytes {start}-" in h, "Incorrect HTTP range")
                        etag = re.search(r'(?m)^etag:\s*(.+)$', h)
                        if etag:
                            token = path.with_suffix(path.suffix+".etag")
                            value = etag[1].strip()
                            if start and token.exists():
                                require(token.read_text() == value, "Source changed during resume")
                            token.write_text(value)
                    dest.write(block)
                    data.extend(block)
                    t = progress(data, audio)
                    if int(t//15) != last:
                        print(time.strftime("%H:%M:%S"), path.name, round(t, 2), "s", flush=True)
                        last = int(t//15)
                    if t >= goal:
                        return True
        finally:
            if proc.poll() is None:
                proc.terminate()
    if len(data) == length:
        return False
    status = response_headers(headers)
    require(not re.search(r"HTTP/\S+ (403|404|410|416)", status), f"Unavailable {url}")
    raise OSError(f"Short response for {path.name}, received {len(data)} bytes")


def response_headers(headers):
    status = headers.read_text(encoding="latin1") if headers.exists() else ""
    for line in status.splitlines():
        if line.startswith(("HTTP/", "Date:", "Retry-After:")):
            print(line, flush=True)
    return status


def fetch(url, path, seconds):
    for _ in range(6):
        try:
            ready = transfer(url, path, seconds, 3_200_000)
        except OSError as exc:
            print(exc, "retry a smaller range in 180 seconds", flush=True)
            time.sleep(180)
            ready = transfer(url, path, seconds, 256_000)
        if ready:
            return
        print(path.name, "continuing after", path.stat().st_size, "bytes", flush=True)
        time.sleep(20)
    raise OSError(f"Insufficient packets in {path.name}")


def convert_video(src, dest, seconds):
    data = src.read_bytes()
    stream = video_info(data)
    ends = video_endpoints(data)
    n = seconds*FPS
    require(len(ends) >= n, f"Too few complete packets in {src.name}")
    # Decode straight from the original prefix. Do not retime, seek, or
    # synthesize the index of an otherwise incomplete archive download.
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-xerror",
           "-y", "-threads", "2", "-protocol_whitelist", "file", "-format_whitelist", "avi",
           "-i", str(src), "-map", "0:v:0", "-frames:v", str(n), "-fps_mode", "passthrough",
           "-an", "-threads", "2", "-c:v", "ffv1", "-level", "3", "-slices", "4",
           "-pix_fmt", "yuv420p", "-g", "1", str(dest)]
    subprocess.run(cmd, check=True, timeout=240, creationflags=FLAGS)
    with dest.open("rb") as fp:
        clip = video_info(fp.read(8192))
    require(clip["frames"] == n and clip["fourcc"] == "FFV1", "Incorrect output length or codec")
    opts = cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2]
    a, b = cv2.VideoCapture(str(src), *opts), cv2.VideoCapture(str(dest), *opts)
    try:
        for i in range(n):
            ok1, x = a.read()
            ok2, y = b.read()
            require(ok1 and ok2 and x.shape == y.shape and cv2.norm(x, y, cv2.NORM_INF) == 0,
                    f"{src.name} decoded frame {i} differs")
        require(not b.grab(), "Extra output frames")
    finally:
        a.release()
        b.release()
    packets = data[data.index(b"movi")+4:ends[n-1]]
    return dict(frame_start=0, frame_count=n, fps=FPS, source_bytes=ends[n-1],
                verified_original_frames=n, verified_decoded_frames=n,
                source_stream=stream, clip_stream=clip, verified_packet_bytes=len(packets),
                sha256_original_video_packets=sha256(packets).hexdigest())


def convert_audio(src, dest, seconds):
    n = seconds*RATE
    with wave.open(str(src), "rb") as f:
        require((f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, RATE, 2),
                "Expected mono 16 kHz, signed 16-bit PCM")
        pcm = f.readframes(n)
    require(len(pcm) == 2*n, "Short original audio")
    with wave.open(str(dest), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        f.writeframes(pcm)
    with wave.open(str(dest), "rb") as f:
        require(f.getnframes() == n and f.readframes(n) == pcm, "Audio mismatch")
    return dict(sample_rate=RATE, channels=1, pcm_width_bits=16, first_sample=0,
                identical_samples=n, sha256_pcm=sha256(pcm).hexdigest())


def publish(name, url, src, folder, seconds):
    suffix = ".wav" if name == "mix" else ".avi"
    pending = folder/(name+".pending"+suffix)
    target = folder/(name+suffix)
    marker = folder/(name+".json")
    if marker.exists():
        record = json.loads(marker.read_text(encoding="utf8"))
        require(record["source"] == url and record["seconds"] == seconds and
                sha256(target.read_bytes()).hexdigest() == record["sha256_output"],
                f"Stale or modified file {target}")
        return record
    convert = convert_audio if name == "mix" else convert_video
    record = dict(name=name, source=url, seconds=seconds, **convert(src, pending, seconds))
    record["sha256_output"] = sha256(pending.read_bytes()).hexdigest()
    pending.replace(target)
    save(marker, record)
    print(time.strftime("%H:%M:%S"), "verified", target.name, seconds, "s", flush=True)
    return record


def run(meeting, seconds, folder, cache, network, order):
    folder.mkdir(exist_ok=True, parents=True)
    identity = dict(meeting=meeting, interval_seconds=[0, seconds], interval_type="half-open")
    job = folder/"request.json"
    if job.exists():
        require(json.loads(job.read_text(encoding="utf8")) == identity,
                "Output folder already belongs to another excerpt")
    else:
        require(not any(folder.iterdir()), "Refusing to mix existing media with a new excerpt")
        save(job, identity)
    jobs = {}
    # Only conversion runs concurrently with the next single HTTP transfer.
    with ThreadPoolExecutor(max_workers=1) as pool:
        for name in order:
            for task in jobs.values():
                if task.done():
                    task.result()
            url = original(meeting, name)
            src = cache/url.rsplit("/", 1)[1]
            if network and not (folder/(name+".json")).exists():
                fetch(url, src, seconds)
            jobs[name] = pool.submit(publish, name, url, src, folder, seconds)
    report = dict(**identity, video=[jobs[k].result() for k in NAMES[1:]],
                  audio=jobs["mix"].result(), ok=True)
    save(folder/"verified.json", report)
    print("All streams verified", seconds*FPS*4, "frames", seconds*RATE, "samples", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meeting")
    parser.add_argument("--seconds", type=int, default=96)
    parser.add_argument("--order", nargs=5, choices=NAMES, default=NAMES)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fetch", action="store_true", help="Download the selected AMI excerpt")
    mode.add_argument("--offline", type=Path, metavar="CACHE", help="Test cached input only")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z]{2,4}[0-9]{3,5}[A-Za-z]?", args.meeting):
        parser.error("Expected a single AMI meeting ID")
    if not 1 <= args.seconds <= 180 or set(args.order) != set(NAMES):
        parser.error("Use 1 to 180 seconds and include each stream exactly once")
    cv2.setNumThreads(1)
    FETCH.mkdir(parents=True, exist_ok=True)
    if args.fetch:
        cache = FETCH/args.meeting
        cache.mkdir(exist_ok=True)
        run(args.meeting, args.seconds, WORK/"source", cache, True, args.order)
    else:
        with tempfile.TemporaryDirectory(dir=FETCH) as tmp:
            run(args.meeting, args.seconds, Path(tmp), args.offline, False, args.order)


if __name__ == "__main__":
    main()
