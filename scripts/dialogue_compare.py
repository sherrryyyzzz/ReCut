"""Score two finished dialogue edits and make a synchronized side-by-side movie."""
from pathlib import Path
import json
import subprocess
import tempfile

from algorithms.video import engine
from configs import local
from scripts.dialogue_meeting import WORK, OUT, read, write, SECONDS, CREDIT
from scripts.judge_dialogue import judge


def speaker_score(labels, info):
    """Known solo speech only. Abstentions count against overall recall."""
    rows = info["speakers"]
    blocked = info["blocked"]
    result = judge(labels,rows,blocked)
    total = result["eligible_s"]
    correct = result["matched_s"]
    answered = sum(max(0., min(x["end"],r["end"])-max(x["start"],r["start"]))
                   for x in labels["exclusive"] if x["agent"] != blocked
                   for r in rows if r["agent"] is not None)
    return dict(eligible_s=total,correct_s=correct,wrong_s=round(max(0.,answered-correct),3),
                undecided_s=round(total-answered,3),overall_pct=result["matched_pct"],
                each=result["each"])


def score():
    reference = OUT/"labels.json"
    if not reference.exists():
        write(reference,read(WORK/"spare"/"panel_labels.json"))
    labels = read(reference)
    assert labels["duration"] == SECONDS
    data = dict(labels=labels)
    for phase in ("before", "after"):
        info = read(OUT/(phase+".json"))
        assert read(OUT/(phase+"-check.json"))["ok"]
        rows = info["timeline"]
        scores = judge(labels,rows,info["blocked"])
        if info.get("speakers"):
            scores["speaker"] = speaker_score(labels,info)
            scores["all_speakers"] = speaker_score(labels,dict(info,blocked=None))
            print("speaker",scores["speaker"])
        data[phase] = dict(timeline=rows,blocked=info["blocked"],scores=scores)
        write(OUT/(phase+"-scores.json"),scores)
        print(phase, {k:v for k,v in scores.items() if type(v) in (float,int)})
    assert data["before"]["blocked"]==data["after"]["blocked"]
    (OUT/"stats.js").write_text("window.DIALOGUE="+json.dumps(data,ensure_ascii=False,allow_nan=False)+";\n",encoding="utf8")
    return data


def layout(folder, data):
    marks = []
    def label(txt, x, y, size, color="0xf3f7fc", bold=False, times=None):
        key=f"caption_{len(marks)}.txt"
        (folder/key).write_text(txt,encoding="utf8")
        font = "msyhbd" if bold else "msyh"
        spec = (f"drawtext=fontfile='C\\:/Windows/Fonts/{font}.ttc':textfile={key}:"
                f"expansion=none:fontcolor={color}:fontsize={size}:x={x}:y={y}")
        if times:
            spec += ":enable='"+"+".join(f"gte(t,{a})*lt(t,{b})" for a,b in times)+"'"
        marks.append(spec)
    muted, mint, gold = "0xaabbd0","0x51e2bd","0xffc785"
    label("镜外  ReCut",24,22,23,mint,True)
    label("多人会议   /   自动重剪对比",206,18,27,bold=True)
    label("避开 "+data["before"]["blocked"]+" 席     ·     两版共用会议原声", "w-tw-24",25,20,muted)
    for x,phase,title,color in ((24,"before","优化前",gold),(680,"after","优化后",mint)):
        marks.append(f"drawbox=x={x}:y=78:w=6:h=26:color={color}:t=fill")
        label(title,x+17,76,27,color,True)
        scores = data[phase]["scores"]
        label(f"跟拍占比  {scores['matched_pct']:.1f}%      最长近景  {scores['longest_s']:.1f} 秒",x+256,80,20,muted)
        for seat in "ABCD":
            times = [(r["start"],r["end"]) for r in data[phase]["timeline"] if r["agent"]==seat]
            if times:
                label(seat+" 席",x+138,77,26,bold=True,times=times)
    label("发言参考",24,625,22,muted,True)
    for i,seat in enumerate("ABCD"):
        x=150+97*i
        marks.append(f"drawbox=x={x}:y=614:w=83:h=46:color=0x243449:t=fill")
        label(seat,x+32,624,24,muted,True)
        times = data["labels"]["spoken"][seat]
        if times:
            filt = "+".join(f"gte(t,{a})*lt(t,{b})" for a,b in times)
            marks.append(f"drawbox=x={x}:y=614:w=83:h=46:color=0x62e4c4:t=fill:enable='{filt}'")
            label(seat,x+32,624,24,"0x0b2630",True,times)
    label("亮起代表估计发言席位",558,628,19,muted)
    forms = dict(smile="微笑",turn="转头",nod="点头",lift="抬头")
    actions = data["labels"]["gestures"]
    changes = sorted({t for action in actions for t in (action["start"],action["end"])})
    for a,b in zip(changes,changes[1:]):
        notes = [e["agent"]+" 席"+forms[e["form"]] for e in actions if e["start"]<=a<e["end"]]
        if notes:
            label("原片反应    "+"  ·  ".join(notes),816,626,21,gold,True,[(a,b)])
    label("FOSDEM 2022   /   Knowledge management communities panel    ·    CC BY 2.0 BE    ·    节选、裁切及重剪",24,687,17,muted)
    label("跟拍按可出镜的单人发言时长计算", "w-tw-24",687,17,muted)
    return ",".join(marks)


def compare(data):
    with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as tmp:
        folder = Path(tmp)
        graph=("[0:v][1:v]xstack=inputs=2:layout=0_0|656_0:fill=0x101a29,"
               "pad=1344:728:24:120:0x101a29,"+layout(folder,data)+"[v]")
        (folder/"graph.txt").write_text(graph,encoding="utf8")
        target=OUT/"comparison.mp4"
        cmd=[*engine._base(),"-loglevel","error","-filter_complex_threads","2",
             "-threads","2","-i",str(OUT/"before.mp4"),"-threads","2","-i",str(OUT/"after.mp4"),
             "-filter_complex_script","graph.txt","-map","[v]","-map","1:a:0",
             "-r","30","-c:v","libx264","-threads","4","-preset","veryfast","-crf","17",
             "-pix_fmt","yuv420p","-c:a","copy","-movflags","+faststart",
             "-metadata","comment="+CREDIT,str(target)]
        subprocess.run(cmd, cwd=folder, env=engine._child_env(), creationflags=engine._FLAGS,
                       timeout=240, check=True)
        assert abs(engine._probe(target).duration-SECONDS)<.04


def highlights():
    """Three consecutive excerpts from the locked comparison, preserving its audio."""
    ranges = [(15,28),(58,65),(80,86)]
    with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as tmp:
        folder = Path(tmp)
        parts, ordered = [], []
        for i, (a,b) in enumerate(ranges):
            label = f"part{i}.txt"
            (folder/label).write_text(f"片内 {a//60:02}:{a%60:02} – {b//60:02}:{b%60:02}",encoding="utf8")
            parts.append(f"[0:v]trim=start={a}:end={b},setpts=PTS-STARTPTS,"
                         f"drawtext=fontfile='C\\:/Windows/Fonts/msyh.ttc':textfile={label}:"
                         f"expansion=none:fontcolor=0xf2d598:fontsize=21:x=654:y=24[v{i}]")
            parts.append(f"[0:a]atrim=start={a}:end={b},asetpts=PTS-STARTPTS[a{i}]")
            ordered.append(f"[v{i}][a{i}]")
        parts.append("".join(ordered)+f"concat=n={len(ranges)}:v=1:a=1[v][a]")
        target = OUT/"highlights.mp4"
        args = [*engine._base(),"-loglevel","error","-xerror","-filter_complex_threads","2",
                "-threads","2","-i",str(OUT/"comparison.mp4"),"-filter_complex",";".join(parts),
                "-map","[v]","-map","[a]","-r","30","-c:v","libx264","-threads","4",
                "-preset","veryfast","-crf","17","-pix_fmt","yuv420p",*engine._AAC,
                "-metadata","comment="+CREDIT,"-movflags","+faststart",str(target)]
        subprocess.run(args,cwd=folder,env=engine._child_env(),creationflags=engine._FLAGS,
                       timeout=180,check=True)
        assert abs(engine._probe(target).duration-sum(b-a for a,b in ranges)) < .04


if __name__ == "__main__":
    compare(score())
    highlights()
