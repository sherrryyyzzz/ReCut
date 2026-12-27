from configs import local
import cv2,sys, json, numpy as np
from pathlib import Path
cv2.setNumThreads(2)
fo=Path(__file__).parent
ids=['p1','p4','p6','p22']
args=sys.argv
plans=[json.loads((fo/args[1]/(p+'.json')).read_text()) for p in ids]
cap=cv2.VideoCapture("data/projects/2973817be04144b3/raw/master.mp4")
clrs=[(80,240,50),(40,120,255),(0,255,255),(255,140,30)]
def mask(c,t):
 for j,m in enumerate(c['m']):
  if c['absent'] and any(a<=t<b for a,b in c['absent'][j]):continue
  r=np.array(m).T
  x,y,w,h=[np.interp(t,r[0],z) for z in r[1:]]
  yield np.rint(np.array([x,y,x+w,y+h])*[720,540,720,540]).astype(int)
if __name__=='__main__':
 for i in map(int,args[2:]):
  shot=plans[0][i-1]
  lo,hi=round(25*shot['start']),round(25*shot['end'])
  imgs=[]
  cap.set(1,lo)
  samples=list(map(round,np.linspace(lo,hi-1,12)))
  for n in range(lo,hi):
   ok,im=cap.read()
   if n not in samples:continue
   for k,p in enumerate(plans):
    for x,y,u,v in mask(p[i-1],(n-lo)/25):
     cv2.rectangle(im,(x,y),(u-1,v-1),clrs[k],3)
   im=cv2.resize(im,(432,324))
   cv2.putText(im,f'{n/25:.2f}',(6,27),0,.7,(100,220,245),2)
   imgs.append(im)
  cv2.imwrite(str(fo/f'{args[1]}{i}.jpg'),np.vstack([np.hstack(imgs[j:j+3]) for j in range(0,12,3)]))
