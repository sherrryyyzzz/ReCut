"""Extract the four fixed webcam feeds using a single picture clock and shared mix."""
from pathlib import Path
from hashlib import sha256
import json
import subprocess
import cv2
import imageio_ffmpeg

root = Path(__file__).resolve().parent
config = json.loads((root/"source.json").read_text(encoding="utf8"))
source = root/"panel96-cfr.mp4"
ff = imageio_ffmpeg.get_ffmpeg_exe()
raw = root/"raw"
raw.mkdir(exist_ok=True)
command = [ff,"-hide_banner","-nostdin","-loglevel","error","-xerror","-threads","3",
           "-i",str(source),"-filter_complex_threads","3"]
outputs = []
graph = ["[0:v]split=4[a][b][c][d]"]
for seat, c in config["crops"].items():
    graph.append(f"[{seat.lower()}]crop={c['w']}:{c['h']}:{c['x']}:{c['y']},"
                 f"scale=570:480:flags=lanczos,pad=640:480:34:0:black,setsar=1[{seat}out]")
    outputs.extend(["-map",f"[{seat}out]","-map","0:a:0","-c:v","libx264","-preset","veryfast",
                    "-threads","2","-crf","15","-g","50","-c:a","copy","-movflags","+faststart",
                    str(raw/(seat+".mp4"))])
subprocess.run(command+["-filter_complex",";".join(graph)]+outputs,
               check=True,creationflags=subprocess.CREATE_NO_WINDOW)

records = {}
for video in [source]+[raw/(s+".mp4") for s in config["crops"]]:
    cap = cv2.VideoCapture(str(video))
    width, height, fps, count = (cap.get(k) for k in (3,4,5,7))
    cap.release()
    assert (width,height)==((1280,720) if video==source else (640,480))
    assert fps==25 and count==2400
    sound = subprocess.check_output([ff,"-loglevel","error","-xerror","-i",str(video),"-map",
                                     "0:a:0","-f","s16le","-ar","48000","-ac","2","pipe:1"],
                                    creationflags=subprocess.CREATE_NO_WINDOW)
    assert len(sound)==48000*4*96
    records[video.relative_to(root).as_posix()] = dict(
        width=width,height=height,fps=fps,frames=count,
        sha256=sha256(video.read_bytes()).hexdigest(),audio_sha256=sha256(sound).hexdigest())
assert len({v["audio_sha256"] for v in records.values()}) == 1
(root/"validation.json").write_text(json.dumps(records,indent=2),encoding="utf8")
print("complete")
