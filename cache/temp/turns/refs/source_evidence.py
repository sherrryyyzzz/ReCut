"""Extract source evidence only, not edited frames. Each strip = before, first, midpoint, last, after."""
from pathlib import Path
import json
import cv2, numpy as np
root=Path(__file__).resolve().parent
d=json.loads((root/'reference.json').read_text('utf-8'))
out=root/'source_evidence'
out.mkdir(exist_ok=True)
sheets={}
for key in ['occluded','profile','gestures']:
    for event in d[key]:
        e=event['agent']; a=event['start']; b=event['end']
        first=round(25*a); last=round(25*b)-1
        tiles=[max(0,first-6),first,(first+last)//2,last,min(1999,last+6)]
        label=f"{e}  {event.get('form',key)}   {a:.2f} - {b:.2f} s"
        if key=='gestures':
            label+='  visual' if event.get('source') else '  AMI'
        sheets.setdefault(key,[]).append((e,tiles,label))
frames={}
for agent,cam in d['camera'].items():
    cap=cv2.VideoCapture(str(root.parent/'ami'/'ES2003a'/(cam+'.avi')),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    need={i for rows in sheets.values() for p,times,_ in rows if p==agent for i in times}
    for i in range(2000):
        assert cap.grab()
        if i not in need:continue
        ok,frame=cap.retrieve();assert ok
        cv2.rectangle(frame,(0,0),(64,20),(8,8,8),-1)
        cv2.putText(frame,f"{i/25:.2f}",(4,15),0,.5,(230,240,255),1,cv2.LINE_AA)
        frames[agent,i]=frame
    cap.release()
for key,rows in sheets.items():
    for start in range(0,len(rows),5):
        page=[]
        for agent,times,label in rows[start:start+5]:
            strip=np.hstack([frames[agent,i] for i in times])
            bar=np.full((32,strip.shape[1],3),25,np.uint8)
            cv2.putText(bar,label,(10,22),0,.6,(215,231,255),1,cv2.LINE_AA)
            page.extend((bar,strip))
        fn=out/f"{key}_{start//5+1}.jpg"
        with fn.open('xb') as f:
            f.write(cv2.imencode('.jpg',np.vstack(page),[cv2.IMWRITE_JPEG_QUALITY,95])[1].tobytes())
        print(fn)
