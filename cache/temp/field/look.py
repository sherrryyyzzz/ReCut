from configs.local import CACHE
import cv2,sys,numpy as np
from pathlib import Path
p=CACHE/"temp"/"field"
for filename in sys.argv[1:]:
    fn=p/filename
    v=cv2.VideoCapture(str(fn),cv2.CAP_FFMPEG)
    print(filename,v.get(3),v.get(4),v.get(5),v.get(7),flush=True)
    frames=[];n=0
    freq=round(v.get(5)*5)
    while v.grab() and len(frames)<40:
        if n%freq==0:
            r,f=v.retrieve()
            f=cv2.resize(f,(240,180))
            cv2.putText(f,str(round(n/v.get(5))),(8,20),0,.5,(60,180,255),2)
            frames.append(f)
        n+=1
    v.release()
    print(n,flush=True)
    if not frames:continue
    while len(frames)%4:frames.append(np.zeros_like(frames[0]))
    cv2.imwrite(str(fn.with_suffix('.jpg')),np.vstack([np.hstack(frames[i:i+4]) for i in range(0,len(frames),4)]))
