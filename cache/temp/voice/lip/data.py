from scripts import independent_meeting as m
from algorithms.optimization import dialogue_signal as s
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np
cv2.setNumThreads(1)
P=Path(__file__).parent
doc=m.tm.load('seat',m.FOLDER)
labels=m.tm.read(m.OUT/"labels.json")
samples={}; montage=[]
for seat,cam in zip("ABCD",["v2","v1","v3","v4"]):
 raw=sorted([(r["start"],r["id"],s._observations(r)) for r in doc["shots"] if r["video"]==cam and s._observations(r)])
 file=s._local(m.FOLDER,next(v["proxy"] for v in doc["videos"] if v["id"]==cam),r'proxy/[A-Za-z0-9_-]+\.mp4')
 origin={sid:start for start,sid,_ in raw}
 regs=[]
 old=s._register
 def reg(a,b,mt=None):
  score=old(a,b,mt)
  regs.append((a,b,mt,score))
  return score
 with patch.object(s,"_register",reg):
  result=s._scan(file,tuple(raw))
 rec=[]
 for sid,rows in result.items():
  for t,*_,score in rows:
   if score==None:continue
   while regs[0][-1]==None:regs.pop(0)
   a,b,mt,rawscore=regs.pop(0)
   assert abs(rawscore-score)<1e-5 or abs(rawscore*.2-score)<1e-5
   tm=t+origin[sid]
   lab=next((r["agent"] for r in labels["exclusive"] if r["start"]<=tm<r["end"]),'X')
   rec.append((a,b,mt or (32,60),tm,lab,score))
 for name,v in zip("abmtls",zip(*rec)):
  samples[seat+name]=np.array(v)
 print(seat, len(rec), file,np.median(samples[seat+'m'],axis=0),flush=True)
 feat=[]
 for when in [True,False]:
  sub=[(a,mt) for a,b,mt,t,lab,score in rec if (lab==seat)==when]
  for k in np.linspace(0,len(sub)-1,5,dtype=int):
   a,mt=sub[k]; xx,yy=mt
   i=cv2.cvtColor(cv2.resize(a,(128,160)),cv2.COLOR_GRAY2BGR)
   cv2.rectangle(i,(xx*2-24,yy*2-16),(xx*2+24,yy*2+20),(0,0,255),1)
   feat.append(i)
 montage.append(np.hstack(feat))
np.savez(P/'data.npz',**samples)
cv2.imwrite(str(P/'montage.jpg'),np.vstack(montage))

