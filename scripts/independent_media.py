"""Single-connection access to the public AMI low-size AVI and headset mix.

Run as a module after freezing. --probe checks in candidate order, --fetch
consumes a separately committed selection. Neither mode reads annotations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import cv2
import imageio_ffmpeg

from scripts.independent_lock import verify, WORK, OUT
from scripts.blind_source import (FPS, RATE, FLAGS, NAMES, original, require, save,
                                  video_endpoints, video_info)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def check(row, lock):
    require(row["freeze"] == lock, "Freeze mismatch")
    require(re.fullmatch(r"[A-Za-z]{2,4}[0-9]{3,5}[A-Za-z]?", row["meeting"]), "Bad AMI ID")
    require(set(row["camera"]) == set("ABCD") and set(row["camera"].values()) == set(NAMES[1:])
            and row["blocked"] in row["camera"], "Need four separate camera streams")
    a,b = row["start"],row["end"]
    require(0 <= a < b and abs((b-a)-row["seconds"]) < 1e-6 and
            all(abs(t*FPS-round(t*FPS))<1e-6 for t in (a,b)), "Expected frame-exact interval")


def order(row):
    return [row["camera"][s] for s in dict.fromkeys(row["blocked"]+"ABCD")]


def request(url, path, start, stop, enough=None):
    """Read [start, stop) sequentially, accepting only matching bytes of one entity."""
    headers = path.with_suffix(path.suffix+".headers")
    token = path.with_suffix(path.suffix+".etag")
    args = ["curl","--fail","--silent","--show-error","--proto","=https","--limit-rate","24K",
            "--connect-timeout","15","--max-time","30" if stop-start<=8192 else "600",
            "--speed-time","45","--speed-limit","512","--range",f"{start}-{stop-1}",
            "-D",str(headers),url]
    info = dict(at=now(),url=url,start=start,stop=stop,status=None,received=0)
    print(now(),url,start,stop-1,flush=True)
    try:
        with subprocess.Popen(args,stdout=subprocess.PIPE,creationflags=FLAGS) as proc:
            try:
                first = proc.stdout.read(min(65536,stop-start))
                h = headers.read_text(encoding="latin1") if headers.exists() else ""
                codes = re.findall(r"(?mi)^HTTP/\S+ (\d{3})",h)
                info["status"] = int(codes[-1]) if codes else None
                if info["status"] != 206:
                    raise OSError(f"HTTP {info['status']} for {url}")
                span = re.search(r"(?mi)^Content-Range:\s*bytes (\d+)-(\d+)/(\d+)",h)
                require(span and int(span[1]) == start and int(span[2])+1 == min(stop,int(span[3])),
                        f"Wrong content range {url}")
                info["total"] = int(span[3])
                tag = re.search(r"(?mi)^(?:ETag|Last-Modified):[ \t]*(.+)$",h)
                etag = tag[1].strip() if tag else ""
                require(etag and (not token.exists() or token.read_text() == etag), "Source changed")
                token.write_text(etag)
                info["validator"] = etag
                size = int(span[2])+1-start
                with path.open("ab") as dest:
                    block = first
                    while block:
                        info["received"] += len(block)
                        require(info["received"]<=size, "Range overflow")
                        dest.write(block)
                        if enough and enough(block):
                            break
                        block = proc.stdout.read(65536)
                    else:
                        if proc.wait() or info["received"] != size:
                            raise OSError(f"Short transfer {url}")
            finally:
                if proc.poll() is None:
                    proc.terminate()
        return info
    finally:
        with (WORK/"requests.jsonl").open("a",encoding="utf8") as fp:
            print(json.dumps(info),file=fp)
        print(now(),"HTTP",info["status"],info["received"],"bytes",flush=True)


def audio_start(path, end):
    with wave.open(str(path),"rb") as f:
        require((f.getnchannels(),f.getframerate(),f.getsampwidth()) == (1,RATE,2)
                and f.getnframes()>=round(end*RATE),"Expected sufficient mono 16 kHz PCM")
    return path.read_bytes().index(b"data")+8


def header(meeting, name, end):
    folder = WORK/"fetch"/meeting
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/(name+".header")
    record = folder/(name+".probe.json")
    if record.is_file():
        info = read(record)
        require(info["sha256"]==digest(path), "Changed header")
    else:
        path.write_bytes(b"")
        info = request(original(meeting,name),path,0,8192)
        require(info["received"]==8192, "Short header")
        info["sha256"] = digest(path)
        save(record,info)
    if name=="mix":
        info["offset"] = audio_start(path,end)
    else:
        stream = video_info(path.read_bytes())
        require(stream["frames"]>=round(end*FPS),"Video too short")
        info["stream"] = stream
    return path,info


def probe(lock):
    rows = read(WORK/"candidates.json")
    report = dict(freeze=lock,attempts=[],rank=None,index=None,started=now())
    for index,row in enumerate(rows):
        check(row,lock)
        rank = row.get("rank",index+1)
        mid = row["meeting"]
        attempt = dict(rank=rank,index=index,meeting=mid,streams={})
        report["attempts"].append(attempt)
        try:
            for name in order(row)+["mix"]:
                attempt["streams"][name] = header(mid,name,row["end"])[1]
        except (OSError,ValueError,wave.Error,EOFError) as exc:
            attempt["error"] = str(exc)
            print(now(),"skipped",rank,mid,exc,flush=True)
            save(WORK/"probe.json",report)
            continue
        report.update(rank=rank,index=index,meeting=mid,candidate=row,finished=now())
        save(WORK/"probe.json",report)
        print(now(),"rank",rank,"index",index,mid,flush=True)
        return
    save(WORK/"probe.json",report)
    raise OSError("No eligible candidate had all five streams available")


def transfer(row,name):
    mid,end = row["meeting"],row["end"]
    head,info = header(mid,name,end)
    url = original(mid,name)
    if name=="mix":
        start = info["offset"]+round(row["start"]*RATE)*2
        stop = info["offset"]+round(end*RATE)*2
        path = head.with_name(f"mix-{start}-{stop}.pcm")
        if not path.exists():
            path.write_bytes(head.read_bytes()[start:stop])
        enough = None
    else:
        start,stop = 0,info["total"]
        path = head.with_name(name+".avi")
        if not path.exists():
            path.write_bytes(head.read_bytes())
        data = bytearray(path.read_bytes())
        target = min(round(end*FPS)+8,info["stream"]["frames"])
        def enough(block):
            data.extend(block)
            return len(video_endpoints(data))>=target
        if enough(b""):
            return path
    key = path.with_suffix(path.suffix+".etag")
    if not key.exists():
        key.write_text(info["validator"])
    require(key.read_text()==info["validator"], "Cached stream mismatch")
    offset = start+path.stat().st_size
    while offset < stop:
        # Bound every request even if the server is willing to send the full file.
        request(url,path,offset,min(stop,offset+8*1024*1024),enough)
        offset = start+path.stat().st_size
        if enough and enough(b""):
            break
    return path


def convert_video(src,dest,row):
    a,b = (round(row[k]*FPS) for k in ("start","end"))
    data = src.read_bytes()
    stream = video_info(data)
    ends = video_endpoints(data)
    require(len(ends)>=b,"Insufficient complete video packets")
    # The last downloaded block may end in a partial packet. Keep that data
    # in the resume cache, but feed ffmpeg only complete original packets.
    with tempfile.TemporaryDirectory(dir=src.parent) as staging:
        complete = Path(staging)/"complete.avi"
        complete.write_bytes(memoryview(data)[:ends[-1]])
        args = [imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-loglevel","error","-xerror","-y",
                "-threads","2","-protocol_whitelist","file","-format_whitelist","avi","-i",str(complete),
                "-map","0:v:0","-vf",f"trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS",
                "-frames:v",str(b-a),"-fps_mode","passthrough","-an","-threads","2","-c:v","ffv1",
                "-level","3","-slices","4","-pix_fmt","yuv420p","-g","1",str(dest)]
        subprocess.run(args,check=True,timeout=300,creationflags=FLAGS)
    with dest.open("rb") as fp:
        clip = video_info(fp.read(8192))
    require(clip["frames"]==b-a and clip["fourcc"]=="FFV1","Wrong clip clock or codec")
    opts = cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]
    x,y = cv2.VideoCapture(str(src),*opts),cv2.VideoCapture(str(dest),*opts)
    try:
        for i in range(a):
            require(x.grab(),f"Source frame {i} missing")
        for i in range(a,b):
            ok1,p = x.read()
            ok2,q = y.read()
            require(ok1 and ok2 and p.shape==q.shape and cv2.norm(p,q,cv2.NORM_INF)==0,
                    f"Frame mismatch {src.name} at {i}")
        require(not y.grab(),"Extra output frames")
    finally:
        x.release()
        y.release()
    packets = data[ends[a-1] if a else data.index(b"movi")+4:ends[b-1]]
    return dict(frame_start=a,frame_count=b-a,fps=FPS,source_bytes=ends[b-1],source_stream=stream,
                clip_stream=clip,verified_original_frames=b-a,verified_decoded_frames=b-a,
                verified_packet_bytes=len(packets),sha256_original_video_packets=sha256(packets).hexdigest())


def convert_audio(src,dest,row):
    a,b = (round(row[k]*RATE) for k in ("start","end"))
    pcm = src.read_bytes()
    require(len(pcm)==2*(b-a),"PCM sample count mismatch")
    with wave.open(str(dest),"wb") as f:
        f.setparams((1,2,RATE,0,"NONE","not compressed"))
        f.writeframes(pcm)
    with wave.open(str(dest),"rb") as f:
        require(f.getnframes()==b-a and f.readframes(b-a)==pcm,"PCM mismatch")
    return dict(sample_rate=RATE,channels=1,pcm_width_bits=16,first_sample=a,
                identical_samples=b-a,sha256_pcm=sha256(pcm).hexdigest())


def publish(src,folder,row,name):
    suffix = ".wav" if name=="mix" else ".avi"
    target = folder/(name+suffix)
    pending = folder/(name+".pending"+suffix)
    convert = convert_audio if name=="mix" else convert_video
    record = dict(name=name,source=original(row["meeting"],name),seconds=row["seconds"],
                  **convert(src,pending,row))
    record["sha256_output"] = digest(pending)
    pending.replace(target)
    save(folder/(name+".json"),record)
    print(now(),"verified",target.name,flush=True)
    return record


def prefetch(lock, name):
    """Allow one later camera to transfer during retry delays on a different file."""
    row=read(WORK/"selection.json")
    check(row,lock)
    folder=WORK/"source"
    assert read(folder/"request.json")["meeting"]==row["meeting"] and name in order(row)
    marker=folder/(name+".loading")
    with marker.open("x") as f:
        f.write(now())
    try:
        if not (folder/(name+".json")).exists():
            publish(transfer(row,name),folder,row,name)
    finally:
        marker.unlink()


def fetch(lock):
    row = read(WORK/"selection.json")
    check(row,lock)
    folder = WORK/"source"
    folder.mkdir(parents=True,exist_ok=True)
    identity = dict(meeting=row["meeting"],interval_seconds=[row["start"],row["end"]],
                    interval_type="half-open",freeze=lock)
    job = folder/"request.json"
    if job.exists():
        require(read(job)==identity,"Source folder contains another selection")
    else:
        require(not any(folder.iterdir()),"Unexpected source files")
        save(job,identity)
    records = {}
    jobs = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        for name in ["mix"]+order(row):
            for task in jobs.values():
                if task.done():
                    task.result()
            marker = folder/(name+".json")
            deadline=time.monotonic()+900
            while (folder/(name+".loading")).exists():
                if time.monotonic()>deadline:
                    raise TimeoutError(name)
                time.sleep(2)
            if marker.exists():
                rec = read(marker)
                target = folder/(name+(".wav" if name=="mix" else ".avi"))
                require(rec["source"]==original(row["meeting"],name) and rec["seconds"]==row["seconds"]
                        and rec["sha256_output"]==digest(target),"Previously verified file changed")
                records[name] = rec
            else:
                src = transfer(row,name)
                jobs[name] = pool.submit(publish,src,folder,row,name)
    records.update({k:t.result() for k,t in jobs.items()})
    report = dict(**identity,video=[records[k] for k in NAMES[1:]],audio=records["mix"],ok=True)
    save(folder/"verified.json",report)
    print(now(),"all streams verified",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe",action="store_true")
    mode.add_argument("--fetch",action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    lock = verify()
    (probe if args.probe else fetch)(lock)
