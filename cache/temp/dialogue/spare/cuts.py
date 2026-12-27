from pathlib import Path
import numpy as np,cv2
v=cv2.VideoCapture('panel595.mp4',cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
prev=None
active=-1
switch=[]
grid=[]
i=0
while True:
 ok,x=v.read()
 if not ok:break
 scores=[]
 for j in range(4):
  y=121+124*j
  tile=x[y:y+120,1142:1262].astype(np.int16)
  edge=np.concatenate((tile[:3].reshape(-1,3),tile[-3:].reshape(-1,3),tile[:,:3].reshape(-1,3),tile[:,-3:].reshape(-1,3)))
  b,g,r=edge.T
  scores.append(int(np.sum((b-r>70)&(b-g>30)&(b>130))))
 now=int(np.argmax(scores)) if max(scores)>390 else -1
 if now!=active:
  switch.append((i,i/25,now+1,scores))
  active=now
 gray=cv2.resize(x[:650,:1110],(44,26),interpolation=cv2.INTER_AREA)
 if prev is not None:grid.append((cv2.absdiff(prev,gray).mean(),i,i/25))
 prev=gray
 i+=1
print('switch',switch[:30]);print('count',len(switch),i)
print('largest',sorted(grid,reverse=True)[:12])
