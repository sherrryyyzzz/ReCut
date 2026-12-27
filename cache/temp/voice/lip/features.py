import numpy as np,cv2,inspect
from pathlib import Path
from algorithms.optimization import dialogue_signal as s
from algorithms.optimization.dialogue_signal import _GRID
cv2.setNumThreads(1)
P=Path(__file__).parent
data=np.load(P/'data.npz')
source=inspect.getsource(s._register).split("    mx,my =")[0]+"    return aligned,residual,base\n"
exec(source)
sd={}
for who in 'ABCD':
 vals=[]
 for a,b,(x,y) in zip(*(data[who+key] for key in "abm")):
  aligned,res,base=_register(a,b)
  r=[]
  for j in range(-15,14,7):
   for i in range(-8,9,8):
    lx,rx,ly,ry=max(x+i-6,0),min(x+i+6,64),max(y+j-5,0),min(y+j+5,80)
    sl=np.s_[ly:ry,lx:rx]
    c=a[sl];d=aligned[sl]
    v=res[sl].mean()
    sx,sy=c.std(),d.std()
    r.extend((v,c.mean(),sx,np.abs(c.astype(float)-c.mean()-(d.astype(float)-d.mean())).mean(),abs(sx-sy),np.abs(cv2.Sobel(c,5,0,1)-cv2.Sobel(d,5,0,1)).mean()))
  vals.append([base,*r])
 sd[who]=np.array(vals)
np.savez(P/'f.npz',**sd)

