"""Build a silent simulated alternate camera from the project's original artwork.

Only a derived second view is synthesized here. Its offset is NOT supplied to
the matcher or the project's event labels. Ground truth used in tests: +1.25 s.
"""
from configs.local import SAMPLES
from algorithms.video import engine
import subprocess


def build():
    # Second camera starts 30 frames earlier. Reframe shots 1 and 4 to show
    # only the right side of the court. Others use a slightly tighter lens.
    cmd = [*engine._base(), "-loglevel", "error",
           *engine._input(SAMPLES/"alt.mp4"), *engine._input(SAMPLES/"main.mp4"),
           "-filter_complex_threads","2","-filter_complex",
           "[0:v]trim=start_frame=0:end_frame=30,setpts=PTS-STARTPTS,scale=960:540,setsar=1[p];"
           "[1:v]split=4[a][b][c][d];"
           "[a]trim=start_frame=0:end_frame=72,setpts=PTS-STARTPTS,crop=560:314:720:236,scale=960:540,setsar=1[x];"
           "[b]trim=start_frame=72:end_frame=216,setpts=PTS-STARTPTS,crop=1216:684:46:20,scale=960:540,setsar=1[y];"
           "[c]trim=start_frame=216:end_frame=288,setpts=PTS-STARTPTS,crop=704:396:576:0,scale=960:540,setsar=1[z];"
           "[d]trim=start_frame=288:end_frame=432,setpts=PTS-STARTPTS,crop=1192:670:44:20,scale=960:540,setsar=1[w];"
           "[p][x][y][z][w]concat=n=5:v=1:a=0,fps=24,tpad=stop_mode=clone:stop=1,trim=end_frame=462,eq=contrast=1.03:saturation=.91[v]",
           "-map","[v]","-an",*engine._H264,"-crf","19","-movflags","+faststart",str(SAMPLES/"multicam.mp4")]
    subprocess.run(cmd, check=True, cwd=engine.ROOT,env=engine._child_env(), creationflags=engine._FLAGS)

if __name__=="__main__":
    build()
