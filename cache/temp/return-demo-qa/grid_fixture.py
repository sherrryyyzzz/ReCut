"""Build the local silent return-tracking fixture. No project/API writes."""
import os
from pathlib import Path
import subprocess

import imageio_ffmpeg


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "data/projects/2973817be04144b3/raw/master.mp4"
OUTPUT = HERE / "return-grid.mp4"


def main():
    # Source v1_s3, 12.00 to 13.52 s. The panel uses native 1:1 pixels.
    # Hold each source picture for three ticks, then extend the invisible
    # interval by another 40 ticks. No new facial features are synthesized.
    k = "round(t*25)"
    x = (f"if(lt({k},30),160-2*{k},"
         f"if(lt({k},55),100-364*({k}-30)/25,"
         f"if(lt({k},95),-264,"
         f"if(lt({k},120),624-16*({k}-95),224-2*({k}-120)))))")
    graph = ("[0:v]crop=264:344:96:110,setpts=3*(PTS-STARTPTS),fps=25,"
             "tpad=stop_mode=clone:stop=5,trim=end_frame=110,"
             "loop=loop=40:size=1:start=54,setpts=N/(25*TB)[speaker];"
             f"[1:v][speaker]overlay=x='{x}':y=68:shortest=1,format=yuv420p[out]")
    binary = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
    if not binary.is_relative_to(ROOT):
        raise ValueError("Use ReCut's local runtime/python/python.exe")
    env = {**os.environ, "TEMP": str(HERE), "TMP": str(HERE), "TMPDIR": str(HERE)}
    env.pop("FFREPORT", None)
    cmd = [str(binary), "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
           "-filter_complex_threads", "2", "-threads", "2",
           "-ss", "12", "-t", "1.52", "-i", str(SOURCE),
           "-f", "lavfi", "-i", "color=c=0x142331:size=640x480:rate=25:duration=6,drawgrid=w=32:h=32:t=1:c=0x294457,drawgrid=w=160:h=96:t=1:c=0x36536a",
           "-filter_complex", graph, "-map", "[out]", "-an", "-map_metadata", "-1",
           "-map_chapters", "-1", "-frames:v", "150", "-c:v", "libx264", "-threads:v", "2",
           "-preset", "fast", "-crf", "15", "-g", "25", "-bf", "0", "-movflags", "+faststart",
           str(OUTPUT)]
    subprocess.run(cmd, check=True, cwd=HERE, env=env,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    print(OUTPUT)


if __name__ == "__main__":
    main()

