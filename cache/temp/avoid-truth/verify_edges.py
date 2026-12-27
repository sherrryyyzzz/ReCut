import cv2, numpy as np, json
from pathlib import Path
cv2.setNumThreads(1)
src=Path('data/projects/a5df1be33a90497c/raw')
out=Path('cache/temp/avoid-truth')
out.mkdir(exist_ok=True,parents=True)
clips=['talk','listen','across','side','master']
def cap_for(clip):
 return cv2.VideoCapture(str(src/(clip+'.mp4')),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])

out=out/'after'
src=Path('data/output/avoid-stress/after')
audit=json.loads((out/'audit.json').read_text('utf8'))
def sheet(pid,key,tiles,ncol):
 if not tiles: return
 while len(tiles)%ncol:tiles.append(np.zeros_like(tiles[0]))
 array=np.vstack([np.hstack(tiles[i:i+ncol]) for i in range(0,len(tiles),ncol)])
 cv2.imwrite(str(out/(pid+key+'.jpg')),array,[cv2.IMWRITE_JPEG_QUALITY,93])
def tile(img,text,w,h):
 img=cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA)
 img=cv2.copyMakeBorder(img,12,0,0,0,cv2.BORDER_CONSTANT)
 cv2.putText(img,text,(1,10),cv2.FONT_HERSHEY_SIMPLEX,.34,(255,255,255),1,cv2.LINE_AA)
 return img
import math
for pid,res in audit.items():
 cap=cap_for(pid)
 fps=cap.get(5)
 assert fps==30
 assert cap.get(7)==2880
 risk=set()
 for evt in res['events']:
  a,b=evt['output']
  risk.update(range(math.floor(a*fps+1e-6),math.ceil(b*fps-1e-6)))
 check=set(range(120,207)) if pid=='p22' else set()
 cuts=set()
 for row in json.loads((src/(pid+'.json')).read_text('utf8'))['rows']:
  first,last=round(row['start']*fps),round(row['end']*fps)-1
  cuts.update([first,(first+last)//2,last])
 edges=[];start=[];whole=[]
 for k in range(2880):
  if not cap.grab():raise ValueError(k)
  if k not in risk|check|cuts:continue
  ok,img=cap.retrieve()
  assert ok
  if k in risk:
   roi=img[-130:,-285:] if pid in ('p1','p4') else img[-130:,:285]
   edges.append(tile(roi,str(k),86,40))
  if k in check:start.append(tile(img,str(k),123,92))
  if k in cuts:whole.append(tile(img,f'{k} {k/30:.2f}',170,127))
 print(pid,len(risk),len(cuts),len(check),len(risk|check|cuts),flush=True)
 cap.release()
 sheet(pid,'-edges',edges,22 if pid!='p4' else 6)
 sheet(pid,'-start',start,10)
 sheet(pid,'-whole',whole,9)
