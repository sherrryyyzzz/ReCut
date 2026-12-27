"""Build the 24-second screening reel from the actual meeting exports."""
from pathlib import Path
import subprocess
import tempfile

from algorithms.video import engine
from configs import local
from scripts.check_field import EXAMPLE

OUT = local.OUT/"avoid-stress"
SCENES = [
    ("p1", 19.2, "深色上衣", "补回内容", "旧版跳过了这段。新版切到同期近景，保留原来的讨论声。"),
    ("p22", 2., "蓝衬衫", "避开背影", "留意第 4 秒的左下角，旧版仍能看见蓝衬衫成员俯身落座。"),
    ("p4", 15.6, "绿背心", "少切一次", "听第 19.2 秒附近的发言。新版保持双人构图，讲话中途没有切换机位。"),
    ("p6", 87., "米色衬衫", "连贯收尾", "留意第 90.8 秒前后。新版提前接入蓝衬衫近景，让同一个画面延续到片尾。"),
]


def layout(root, i, start, name, title, note):
    lines = []
    def label(txt, x, y, size, color="0xf3f7fc", bold=False):
        key = f"caption_{i}_{len(lines)}.txt"
        (root/key).write_text(txt, encoding="utf8")
        font = "msyhbd" if bold else "msyh"
        lines.append(f"drawtext=fontfile='C\\:/Windows/Fonts/{font}.ttc':textfile={key}:"
                     f"expansion=none:fontcolor={color}:fontsize={size}:x={x}:y={y}")
    accent, muted, gold = "0x53e2bf", "0xa2b5c8", "0xffc279"
    label(f"0{i+1}   /   04", 24, 32, 24, accent, True)
    label("避开"+name, 184, 22, 37, bold=True)
    label(title, 460, 31, 26, accent, True)
    label(f"主片时间    {start:.1f}  –  {start+6:.1f} 秒      /      仅播放新版原声", "w-tw-24", 34, 22, muted)
    for x, col, title in ((20,muted,"输入主片"), (544,gold,"优化前"), (1068,accent,"优化后")):
        lines.append(f"drawbox=x={x}:y=100:w=6:h=25:color={col}:t=fill")
        label(title, x+18, 99, 24, col, True)
    if i==0:
        label("旧版无对应画面", "(w-tw)/2", 286, 30, gold, True)
        label("19.2 – 29.6 秒整段跳过", "(w-tw)/2", 348, 22, muted)
    label(note, 24, 550, 27, bold=True)
    label("镜外  ReCut     /     四人会议自动重剪", 24, 612, 20, muted)
    label("AMI Meeting Corpus  ·  IN1002     /     CC BY 4.0     /     已节选、缩放及重剪", "w-tw-24", 613, 19, muted)
    return ",".join(lines)


def build():
    with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as tmp:
        root = Path(tmp)
        args = [*engine._base(), "-v", "error", "-filter_complex_threads", "2"]
        filters, parts = [], []
        for i, (pid, start, name, title, note) in enumerate(SCENES):
            paths = [local.PROJECTS/EXAMPLE/"raw/master.mp4", OUT/"before"/(pid+".mp4"),
                     OUT/"after"/(pid+".mp4")]
            ids = []
            for j, path in enumerate(paths):
                n = 3*i+j
                if i == 0 and j == 1:
                    args.extend(["-f","lavfi","-i","color=c=0x1c2c3e:s=512x384:r=30:d=6"])
                else:
                    args.extend(["-ss",str(start),"-t","6.04","-threads","1","-i",str(path)])
                filters.append(f"[{n}:v]fps=30,scale=512:384:flags=lanczos,setsar=1,"
                               f"trim=end_frame=180,setpts=PTS-STARTPTS,format=yuv420p[v{n}]")
                ids.append(f"[v{n}]")
            style = layout(root, i, start, name, title, note)
            filters.append("".join(ids)+"xstack=inputs=3:layout=0_0|524_0|1048_0:fill=0x101a29,"
                           f"pad=1600:660:20:142:0x101a29,{style}[pic{i}]")
            filters.append(f"[{3*i+2}:a]atrim=duration=6,asetpts=PTS-STARTPTS,"
                           f"afade=in:st=0:d=0.06,afade=out:st=5.92:d=0.08[aud{i}]")
            parts.append(f"[pic{i}][aud{i}]")
        filters.append("".join(parts)+"concat=n=4:v=1:a=1[v][a]")
        (root/"graph.txt").write_text(";\n".join(filters), encoding="utf8")
        args.extend(["-filter_complex_script","graph.txt","-map","[v]","-map","[a]",
                     "-r","30","-c:v","libx264","-threads","4","-preset","veryfast","-crf","17",
                     "-pix_fmt","yuv420p","-c:a","aac","-b:a","160k","-movflags","+faststart",
                     "-metadata","comment=AMI Meeting Corpus IN1002 / CC BY 4.0 / ReCut excerpts",
                     str(OUT/"highlights.mp4")])
        subprocess.run(args, cwd=root, env=engine._child_env(), creationflags=engine._FLAGS,
                       timeout=180, check=True)


if __name__ == "__main__":
    build()
