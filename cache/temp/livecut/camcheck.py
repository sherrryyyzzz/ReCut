from configs import local
from algorithms.video import engine
import cv2,sys,numpy as np
cv2.setNumThreads(1)
for file in sys.argv[1:]:
 cap=cv2.VideoCapture(file)
 prev=None
 n=0
 cuts=[]
 while True:
    ok,img=cap.read()
    if not ok:break
    now=engine._signature(img)
    if prev is not None:
        a,b=prev[0],now[0]
        d=cv2.absdiff(a,b).mean()
        if d>19:cuts.append((n,n/25,round(float(d),1),bool(engine._cut(prev,now))))
    n+=1
    prev=now
 print(file,n,n/25,cuts)
 cap.release()
