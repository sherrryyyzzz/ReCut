"""Post-score review. Same timestamp, reference camera and both untouched cuts."""
import argparse
from io import BytesIO
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import cv2

from algorithms.video import engine
from scripts.cues_lock import WORK, OUT, digest, verify
from scripts.cues_trial import DEV
from scripts.turn_meeting import read, write
from scripts import verify_turns as vt

WIDTH, HEIGHT = 1664, 936
LEFT = (20, 568, 1116)
BG, INK, GREY = "0x101a28", "0xf2f6fb", "0xbac9dc"
GOLD, MINT, BLUE = "0xffc581", "0x69e6be", "0xa2c9ff"
DURATION = 5
DEV_EVENTS = (1.08, 9.28, 22.69, 35.77, 66.28, 91.84)


def select(root, keys):
    timing = read(root / "timing.json")
    seal = read(root / "sealed.json")
    assert seal["freeze"] == verify() and read(root / "evaluation.json")["seal_sha256"] == digest(root/"sealed.json")
    assert all(digest(root / n) == sha for n, sha in seal["files"].items())
    assert read(root/"validation.json")["ok"]
    from scripts.cues_metrics import timing as locate
    from scripts.judge_dialogue import _runs
    from scripts.score_turns import recognition
    labels = read(root / "labels.json")
    items = []
    for at in keys:
        matches = [(kind, i, e) for kind in ("brief_detail", "reaction_detail")
                   for i, e in enumerate(timing["after"][kind]) if abs(e["start"]-at) < .0001]
        if not matches:
            # A long turn or the last utterance is useful context but is
            # excluded from the brief-reply denominator. Label it separately.
            event, = [e for e in labels["exclusive"] if abs(e["start"]-at) < .0001]
            assert event["agent"] != seal["selection"]["blocked"]
            def watch(phase):
                plan = read(root / (phase+".json"))
                views = _runs(plan["timeline"], labels["camera"], 96)
                return dict(**event, **locate(event, views), shown_pct=recognition([event],views)["pct"])
            start = max(0, min(96-DURATION, round((at + event["end"]-DURATION)/2)))
            title = "末轮发言" if event == labels["exclusive"][-1] else "独讲"
            items.append(dict(camera=event["agent"], start=start, end=start+DURATION, title=title,
                              before=watch("before"), after=watch("after")))
            continue
        if len(matches) != 1:
            raise ValueError(f"Select a unique event at {at}")
        kind, i, e = matches[0]
        old = timing["before"][kind][i]
        assert (old["agent"], old["start"]) == (e["agent"], at)
        assert e["agent"] != seal["selection"]["blocked"]
        if kind == "brief_detail":
            title = "连续短接话" if e["linked"] else "短接话"
        else:
            title = {"nod": "点头", "shake": "摇头", "turn": "转头"}.get(e["form"], "听众反应")
        start = max(0, min(96-DURATION, int((at + e["end"]-DURATION) / 2 + .5)))
        items.append(dict(camera=e["agent"], start=start, end=start+DURATION, title=title,
                          before=old, after=e))
    return items


def description(row):
    if "shown_pct" in row:
        return "跟拍  %.1f%%" % row["shown_pct"] if row["shown_pct"] else "漏拍"
    if row["status"] == "missed":
        return "漏拍"
    delta = row["delay_ms"]
    if delta > 0:
        return f"晚 {delta} 毫秒入镜"
    if row["complete"]:
        return ("完整  ·  留足首尾" if row["with_context"] else "完整  ·  余量不足")
    return "收尾不全"


def render(folder, root, base, items, dev):
    cuts = [read(root / (n + ".json")) for n in ("before", "after")]
    labels = read(root / "labels.json")
    marks = []
    def text(s, x, y, size, color=INK, bold=False, span=None):
        key = f"line{len(marks)}.txt"
        (folder/key).write_text(s, encoding="utf8")
        font = "msyhbd" if bold else "msyh"
        value = (f"drawtext=fontfile='C\\:/Windows/Fonts/{font}.ttc':textfile={key}:"
                 f"expansion=none:fontcolor={color}:fontsize={size}:x={x}:y={y}")
        if span:
            value += f":enable='gte(t,{span[0]:.4f})*lt(t,{span[1]:.4f})'"
        marks.append(value)
    def bar(x, y, width, height, color, span=None):
        value = f"drawbox=x={x}:y={y}:w={width}:h={height}:color={color}:t=fill"
        if span:
            value += f":enable='gte(t,{span[0]:.4f})*lt(t,{span[1]:.4f})'"
        marks.append(value)

    text("镜外   ReCut", 23, 30, 29, MINT, True)
    text(("调优回看" if dev else "冻结后盲测") + "     /     " + labels["meeting"], 255, 30, 28, bold=True)
    text("原机位与成片同步对照    ·    避开 " + cuts[0]["blocked"] + " 席    ·    保留原声",
         "w-tw-22", 33, 23, GREY)
    bar(20, 92, 1624, 2, "0x304157")
    for x, name, tint in zip(LEFT, ("参考机位", "优化前", "优化后"), (BLUE, GOLD, MINT)):
        bar(x, 126, 6, 32, tint)
        text(name, x+20, 124, 29, tint, True)
    text("AMI Meeting Corpus   /   CC BY 4.0     ·     独立机位节选、缩放及重剪", 22, 877, 20, GREY)
    text("时码从本段会议开头计算    ·    评分后选取示例", "w-tw-22", 877, 20, GREY)
    filters, order, inputs = [], [], []
    for index, item in enumerate(items):
        seat = item["camera"]
        source = base / "meeting/raw" / (seat + ".mp4")
        a, b = item["start"], item["end"]
        lo = index * DURATION
        span = lo, lo + DURATION
        cue = item["after"]
        when = (max(lo, lo + cue["start"]-a), min(span[1], lo + cue["end"]-a))
        text(seat + " 席", 435, 125, 28, BLUE, True, span)
        text(f"{seat} 席{item['title']}", 22, 654, 31, BLUE, True, span)
        text(f"{cue['start']:.2f} – {cue['end']:.2f} 秒", 22, 710, 24, GREY, span=span)
        for n, name in enumerate(("before", "after")):
            x = LEFT[n+1]
            for shot in cuts[n]["timeline"]:
                start, end = max(a, shot["start"]), min(b, shot["end"])
                if end > start:
                    text("画面    " + shot["agent"] + " 席", x+355, 128, 25, INK, True,
                         (lo+start-a, lo+end-a))
            text(description(item[name]), x+2, 654, 31, GOLD if n==0 else MINT, True, span)
            dt = item[name]["delay_ms"]
            msg = ("未覆盖标注时段" if dt is None else "开始时已在画面中" if dt <= 0
                   else "开始后才切入画面")
            text(msg, x+2, 710, 24, GREY, span=span)
        bar(20, 799, 1624, 8, "0x374b64", span)
        bar(20 + round(1624*(when[0]-lo)/DURATION), 794,
            max(4, round(1624*(when[1]-when[0])/DURATION)), 18, BLUE, span)
        text("标注时段", 257, 128, 23, BLUE, True, when)
        bar(LEFT[0], 616, 528, 5, BLUE, when)
        if item["title"] == "连续短接话":
            for e in read(root / "timing.json")["after"]["reaction_detail"]:
                if (e["agent"] == seat and 0 <= e["start"]-cue["end"] < .30
                        and e["end"] <= b and e["form"] == "nod"):
                    nod = (lo+e["start"]-a, lo+e["end"]-a)
                    text("接着点头", 257, 128, 23, GOLD, True, nod)
                    bar(20+round(1624*(nod[0]-lo)/DURATION), 794,
                        max(4, round(1624*(nod[1]-nod[0])/DURATION)), 18, GOLD, span)
                    text(f"随后点头    {e['start']:.2f} – {e['end']:.2f} 秒", 22, 748, 22, GOLD, span=span)
        for x, tint, plan in zip(LEFT[1:], (GOLD, MINT), cuts):
            for shot in plan["timeline"]:
                begin = max(when[0], lo+shot["start"]-a)
                stop = min(when[1], lo+shot["end"]-a)
                if shot["agent"] == seat and stop > begin:
                    bar(x, 616, 528, 5, tint, (begin, stop))
        inputs.extend(["-threads","1","-ss",str(a),"-t",str(DURATION),"-i",str(source)])
        filters.append(f"[{index+2}:v]setpts=PTS-STARTPTS,fps=30,setsar=1[src{index}]")
        for k in range(2):
            filters.append(f"[{k}:v]trim=start={a}:end={b},setpts=PTS-STARTPTS,setsar=1[v{k}_{index}]")
        filters.append(f"[1:a]atrim=start={a}:end={b},asetpts=PTS-STARTPTS[a{index}]")
        order.append(f"[src{index}][v0_{index}][v1_{index}][a{index}]")
    filters.append("".join(order) + f"concat=n={len(items)}:v=3:a=1[orig][old][new][audio]")
    filters.append("[orig][old][new]xstack=inputs=3:layout=0_0|548_0|1096_0:fill=" + BG +
                   f",pad={WIDTH}:{HEIGHT}:20:184:{BG}," + ",".join(marks) + "[canvas]")
    filters.append("color=c=white:s=4x38:r=30[needle]")
    filters.append(f"[canvas][needle]overlay=x='20+1620*mod(t,{DURATION})/{DURATION}':y=784:shortest=1[video]")
    (folder / "filter.txt").write_text(";".join(filters), encoding="utf8")
    args = [*engine._base(), "-loglevel", "error", "-xerror", "-filter_complex_threads", "2"]
    for phase in ("before", "after"):
        args.extend(["-threads", "1", "-i", str(root / (phase + ".mp4"))])
    credit = read(base / "meeting/source.json")["credit"] + " / scored comparison and source camera"
    args.extend([*inputs, "-filter_complex_script", "filter.txt", "-map", "[video]", "-map", "[audio]",
                 "-r", "30", "-c:v", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "17",
                 "-pix_fmt", "yuv420p", *engine._AAC, "-metadata", "comment=" + credit, "-movflags",
                 "+faststart", str(root / "review.mp4")])
    subprocess.run(args, cwd=folder, check=True, timeout=240, env=engine._child_env(), creationflags=engine._FLAGS)


def verify_reel(target, sections):
    """Audit the 25-to-30 fps conversion, both output panels and the source audio clock."""
    count = sum(len(items) for _, _, _, items in sections)
    expected = count * DURATION * 30
    video, _ = vt.decode(target, expected, (), {})
    assert video["ok"] and (video["width"], video["height"]) == (WIDTH, HEIGHT)
    sps = vt.RATE * vt.SAMPLE_BYTES
    samples = bytearray()
    errors = [0., 0., 0.]
    def open_video(path):
        v = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        assert v.isOpened()
        return v
    output = open_video(target)
    for root, base, wav, items in sections:
        with patch.object(engine, "_FORMATS", "wav"), vt._pcm(wav) as audio:
            pcm = audio.read()
        old, new = (open_video(root/(p+".mp4")) for p in ("before", "after"))
        for item in items:
            start = item["start"]
            samples.extend(pcm[start*sps:item["end"]*sps])
            orig = open_video(base / "meeting/raw" / (item["camera"]+".mp4"))
            assert orig.set(1, 25*start) and old.set(1, 30*start) and new.set(1, 30*start)
            frame = -1
            for j in range(30*DURATION):
                ok, triptych = output.read()
                assert ok
                wanted = (10*j+5)//12
                if wanted != frame:
                    ok, raw = orig.read()
                    assert ok
                    frame = wanted
                for i, ref in enumerate((raw, old.read()[1], new.read()[1])):
                    panel = triptych[184:616, LEFT[i]:LEFT[i]+528]
                    error = float(cv2.absdiff(vt.signature(panel), vt.signature(ref)).mean())
                    errors[i] = max(errors[i], error)
            orig.release()
        old.release()
        new.release()
    assert not output.read()[0]
    output.release()
    with vt._pcm(target) as audio:
        sync = vt.compare_audio(BytesIO(samples), audio, count*DURATION*vt.RATE)
    print(target.name, expected, "frames, MAE", errors, "audio", sync["status"], flush=True)
    assert max(errors) < 6 and sync["ok"]
    write(target.parent / "review-check.json", dict(video=video, audio=sync, sha256=digest(target),
          worst_panel_mae=errors, checked_frames=expected, sections=[s[-1] for s in sections]))


def section(dev, keys):
    root = OUT.parent / "development" if dev else OUT
    base = WORK / "development" if dev else WORK
    wav = (DEV if dev else WORK) / "source/mix.wav"
    return root, base, wav, select(root, keys)


def run(blind, check):
    cv2.setNumThreads(1)
    dev = not blind
    sections = [section(True, DEV_EVENTS)]
    if blind:
        sections.append(section(False, blind))
    root, base, wav, items = sections[-1]
    if not check:
        with tempfile.TemporaryDirectory(dir=WORK) as folder:
            render(Path(folder), root, base, items, dev)
    verify_reel(root/"review.mp4", [sections[-1]])
    if blind:
        output = OUT.parent / "review.mp4"
        if not check:
            args = [*engine._base(), "-loglevel", "error", "-xerror", "-filter_complex_threads", "2"]
            for folder, *_ in sections:
                args.extend(["-threads", "2", "-i", str(folder/"review.mp4")])
            ids = " / ".join(read(s[0] / "labels.json")["meeting"] for s in sections)
            credit = ("AMI Meeting Corpus / " + ids + " / https://groups.inf.ed.ac.uk/ami/corpus/ / "
                      "CC BY 4.0 / https://creativecommons.org/licenses/by/4.0/ / comparison excerpts")
            args.extend(["-filter_complex", "[0:a]atrim=end=30[a];[1:a]atrim=end=30[b];"
                         "[0:v][a][1:v][b]concat=n=2:v=1:a=1[v][sound]", "-map", "[v]", "-map", "[sound]",
                         "-r", "30", "-c:v", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "16",
                         "-pix_fmt", "yuv420p", *engine._AAC, "-metadata", "comment="+credit,
                         "-movflags", "+faststart", str(output)])
            subprocess.run(args, check=True, timeout=240, env=engine._child_env(), creationflags=engine._FLAGS)
        verify_reel(output, sections)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--blind", type=float, nargs=6, help="Six post-score event or solo onsets")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.blind, args.check)
