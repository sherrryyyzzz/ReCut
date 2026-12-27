"""Post-edit independent validation and synchronized presentation of the two exports."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
from algorithms.video import engine
from configs import local
from scripts.turn_meeting import WORK,OUT,read,write
from scripts.score_turns import score, recognition


def evaluate(studio):
    root = OUT/"studio" if studio else OUT
    folder = WORK/("studio" if studio else "session")
    labels = read(WORK/("other/labels.json" if studio else "refs/reference.json"))
    data = dict(labels=labels,fps=30)
    write(root/"labels.json",labels)
    for phase in ("before","after"):
        info = read(root/(phase+".json"))
        assert read(root/(phase+"-check.json"))["ok"]
        if not info.get("interrupted") and phase=="before":
            backup = read(folder/"baseline.json")
            assert all(backup[k]==info[k] for k in ("speakers","timeline","blocked"))
            info["interrupted"] = backup["interrupted"]
            write(root/"before.json",info)
        totals = score(labels,info)
        totals["interrupted"] = recognition(labels["exclusive"],info["interrupted"])
        write(root/(phase+"-scores.json"),totals)
        print(phase,totals["speaker"],totals["interrupted"],totals["occluded"],flush=True)
        print({k:v for k,v in totals.items() if type(v) in (int,float)},flush=True)
        data[phase] = dict(scores=totals,**{k:info[k] for k in ("timeline","blocked","speakers")})
    assert data["before"]["blocked"]==data["after"]["blocked"]
    (root/"stats.js").write_text("window.DIALOGUE="+json.dumps(data,ensure_ascii=False,allow_nan=False)+";\n",encoding="utf8")
    return root,data,read(folder/"source.json")


def enabled(spans):
    return "+".join(f"gte(t,{a})*lt(t,{b})" for a,b in spans)


def runs(rows,cam):
    times=[]
    for row in rows:
        if row["agent"]!=cam:
            continue
        a,b=row["start"],row["end"]
        if times and abs(a-times[-1][1])<1.e-5:
            times[-1][1]=b
        else:
            times.append([a,b])
    return times


def graph(folder,data,studio):
    marks=[]
    slate = "0xacbfd6"
    mint,gold = "0x63ebc7","0xffc079"
    def text(value,x,y,pt,color="0xf4f8ff",bold=False,spans=None):
        if spans==[]:
            return
        key=f"item{len(marks)}.txt"
        (folder/key).write_text(value,encoding="utf8")
        font="msyhbd" if bold else "msyh"
        op=(f"drawtext=fontfile='C\\:/Windows/Fonts/{font}.ttc':textfile={key}:expansion=none:"
            f"fontcolor={color}:fontsize={pt}:x={x}:y={y}")
        if spans:
            op+=":enable='"+enabled(spans)+"'"
        marks.append(op)
    def rect(x,y,w,h,color,spans=None):
        op=f"drawbox=x={x}:y={y}:w={w}:h={h}:color={color}:t=fill"
        if spans:
            op+=":enable='"+enabled(spans)+"'"
        marks.append(op)
    text("镜外  ReCut",28,20,23,mint,True)
    topic = "四机位盲测   /   短接话与反应" if data.get("blind") else "四机位会议   /   遮挡与接话"
    if data.get("online"):
        topic = "线上盲测   /   低清反应与接话"
    text("双机位对话   /   侧脸与接话" if studio else topic,202,18,26,bold=True)
    text("避开 "+data["before"]["blocked"]+" 席   ·   保留所有人原声","w-tw-28",23,20,slate)
    marks.append("drawtext=fontfile='C\\:/Windows/Fonts/consolab.ttf':text='%{pts\\:gmtime\\:0\\:%M\\\\\\:%S}':x=742:y=24:fontsize=23:fontcolor=0xd9e6f7")
    for x,phase,name,color in ((28,"before","优化前",gold),(652,"after","优化后",mint)):
        info=data[phase]
        rect(x,73,5,26,color)
        text(name,x+16,71,26,color,True)
        text("画面",x+156,76,19,slate)
        text("判断发言人",x+363,76,19,slate)
        for seat in "ABCD":
            text(seat+" 席",x+212,71,25,bold=True,spans=runs(info["timeline"],seat))
            text(seat+" 席",x+480,71,25,color,True,runs(info["speakers"],seat))
        gaps=[]
        end=0.
        for item in info["speakers"]:
            if item["start"]>end+.001:
                gaps.append([end,item["start"]])
            if item["agent"] is None:
                gaps.append([item["start"],item["end"]])
            end=item["end"]
        if end < data["labels"]["duration"]:
            gaps.append([end,data["labels"]["duration"]])
        text("待定",x+480,74,21,slate,False,gaps)
    text("发言参考",28,623,22,slate,True)
    ref=data["labels"]
    for i,seat in enumerate("ABCD"):
        x=150+i*83
        rect(x,613,70,46,"0x263953")
        text(seat,x+26,623,24,slate,True)
        spans=ref["spoken"][seat]
        if spans:
            rect(x,613,70,46,mint,spans)
            text(seat,x+26,623,24,"0x101d2b",True,spans)
    text("四路话筒估计" if studio else "独立估计" if data.get("online") else "AMI 逐词标注",500,627,17,slate)
    regions = [dict(e,kind=key) for key in ("occluded","profile") for e in ref.get(key,())]
    actions = data["after"]["scores"]["reaction_events"]
    titles=dict(nod="点头",turn="转头",smile="微笑",lift="抬头",look_up="抬头",laugh="笑",shake="摇头",lean="前倾")
    edges=sorted({v for e in regions+actions for v in (e["start"],e["end"])})
    captions={}
    for a,b in zip(edges,edges[1:]):
        names=[e["agent"]+(" 席嘴部被挡" if e["kind"]=="occluded" else " 席侧脸" if studio else " 席口型难辨")
               for e in regions if e["start"]<=a<e["end"]]
        names += [e["agent"]+" 席"+titles.get(e["form"],"有反应") for e in actions if e["start"]<=a<e["end"]]
        if names:
            captions.setdefault("原片    "+"   ·   ".join(dict.fromkeys(names))[:33],[]).append((a,b))
    for caption,spans in captions.items():
        text(caption,688,625,19,gold,True,spans)
    meeting = ref.get("meeting","ES2003a")
    credit = ("Hendrikse et al.    /    Story 6    ·    CC BY-NC 4.0    ·    真人演绎，节选重剪" if studio else
              f"AMI Meeting Corpus    /    {meeting}    ·    CC BY 4.0    ·    独立近景，节选重剪")
    text(data.get("online") or credit,28,682,17,slate)
    note = "参数已冻结   ·   共用原始混音   ·   标注仅供对照" if data.get("blind") else "口型信号缺失测试单独计分，本片使用原始画面"
    text(note,"w-tw-28",682,17,slate)
    return ("[0:v]scale=600:480:force_original_aspect_ratio=decrease:force_divisible_by=2,"
            "pad=600:480:(ow-iw)/2:(oh-ih)/2:0x111d2f,setsar=1[l];"
            "[1:v]scale=600:480:force_original_aspect_ratio=decrease:force_divisible_by=2,"
            "pad=600:480:(ow-iw)/2:(oh-ih)/2:0x111d2f,setsar=1[r];"
            "[l][r]xstack=inputs=2:layout=0_0|624_0:fill=0x111d2f,pad=1280:720:28:116:0x111d2f,"
            +",".join(marks)+"[v]")


def render(root,data,source,studio):
    with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as tmp:
        folder=Path(tmp)
        (folder/"filter.txt").write_text(graph(folder,data,studio),encoding="utf8")
        target=root/"comparison.mp4"
        cmd=[*engine._base(),"-loglevel","error","-xerror","-filter_complex_threads","2",
             "-threads","2","-i",str(root/"before.mp4"),"-threads","2","-i",str(root/"after.mp4"),
             "-filter_complex_script","filter.txt","-map","[v]","-map","1:a:0","-r","30",
             "-c:v","libx264","-threads","4","-preset","veryfast","-crf","17","-pix_fmt","yuv420p",
             "-c:a","copy","-metadata","comment="+source["credit"],"-movflags","+faststart",str(target)]
        subprocess.run(cmd,cwd=folder,env=engine._child_env(),creationflags=engine._FLAGS,check=True,timeout=240)
        assert abs(engine._probe(target).duration-source["duration"])<.04
        cap = cv2.VideoCapture(str(target))
        n=0
        while cap.grab():
            n+=1
        cap.release()
        assert n==30*source["duration"]


def highlights(credit, ranges=None, root=None):
    """Four excerpts from the locked comparison, preserving its audio."""
    ranges = ranges or [(9,17),(25,32),(33,43),(73,78)]
    root = root or OUT
    with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as tmp:
        folder = Path(tmp)
        parts, ordered = [], []
        for i, (a,b) in enumerate(ranges):
            parts.append(f"[0:v]trim=start={a}:end={b},setpts=PTS-STARTPTS[v{i}]")
            parts.append(f"[0:a]atrim=start={a}:end={b},asetpts=PTS-STARTPTS[a{i}]")
            ordered.append(f"[v{i}][a{i}]")
        parts.append("".join(ordered)+f"concat=n={len(ranges)}:v=1:a=1[v][a]")
        target = root/"highlights.mp4"
        args = [*engine._base(),"-loglevel","error","-xerror","-filter_complex_threads","2",
                "-threads","2","-i",str(root/"comparison.mp4"),"-filter_complex",";".join(parts),
                "-map","[v]","-map","[a]","-r","30","-c:v","libx264","-threads","4",
                "-preset","veryfast","-crf","17","-pix_fmt","yuv420p",*engine._AAC,
                "-metadata","comment="+credit,"-movflags","+faststart",str(target)]
        subprocess.run(args,cwd=folder,env=engine._child_env(),creationflags=engine._FLAGS,
                       timeout=180,check=True)
        assert abs(engine._probe(target).duration-sum(b-a for a,b in ranges)) < .04


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio",action="store_true")
    parser.add_argument("--score",action="store_true")
    args=parser.parse_args()
    values=evaluate(args.studio)
    if not args.score:
        render(*values,args.studio)
        if not args.studio:
            highlights(values[2]["credit"])
