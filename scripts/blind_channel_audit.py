"""Independent diagnostic on the earlier Story 6 rehearsal, never on the blind sample."""
import subprocess

import imageio_ffmpeg
import numpy as np

from scripts.blind_lock import OUT, WORK
from scripts.score_turns import recognition
from scripts.turn_meeting import read, write


def check():
    prefix = OUT.parent/"turn-stress/studio"
    info = read(prefix/"after.json")
    labels = read(prefix/"labels.json")
    path = WORK.parent/"turns/other/Story6.flac"
    # Preserve the native channel layout. A forced four-channel conversion
    # can remix quadraphonic material into a different channel assignment.
    args = [imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-i",str(path),"-t","84",
            "-ar","16000","-acodec","pcm_f32le","-f","f32le","-"]
    pcm = subprocess.check_output(args,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    assert len(pcm)==84*16000*4*4
    samples = np.frombuffer(pcm,dtype="<f4").reshape(-1,320,4)
    rms = 20*np.log10(np.sqrt((samples**2).mean(axis=1)).clip(1.e-7))
    rank = np.argsort(-rms,axis=1)
    levels = np.take_along_axis(rms,rank,axis=1)
    valid = (levels[:,0]>-50)&(levels[:,0]-levels[:,1]>9)
    voice = [dict(start=i/50,end=(i+1)/50,agent="ABCD"[rank[i,0]]) for i,ok in enumerate(valid) if ok]
    report = dict(dataset="Story 6, 84 s, non-commercial, separate diagnostic only",
                  overlapping_reference=True,rule="20ms RMS, loudest above -50dBFS and 9 dB above runner-up",
                  mixed_vs_clear=recognition(voice,info["speakers"]),
                  dominant_channel_vs_reference=recognition(labels["exclusive"],voice))
    write(OUT/"channel-audit.json",report)
    print(report)


if __name__=="__main__":
    check()
