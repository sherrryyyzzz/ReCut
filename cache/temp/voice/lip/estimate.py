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
  sl=np.s_[y-4:y+11,x-8:x+8]
  nose=np.s_[y-15:y-4,x-8:x+8]
  c=a[sl]; d=aligned[sl]
  filtered=np.minimum(res[sl],8)
  ctr=np.s_[y-3:y+10,x-5:x+5]
  def ld(sl):
   c=a[sl].astype(float); d=aligned[sl].astype(float)
   return np.abs(c-c.mean()-(d-d.mean())).mean()
  vals.append([base,res[sl].mean(),c.mean(),c.std(),filtered.mean(),np.minimum(res[nose],8).mean(),res[nose].mean(),a[nose].std(),a[ctr].mean(),a[ctr].std(),res[ctr].mean(),np.minimum(res[ctr],8).mean(),ld(ctr),ld(sl),ld(nose),np.maximum(res[sl]-2.,0).clip(0,6).mean(),np.minimum(res[sl],5).mean()])
 sd[who]=np.array(vals)
np.savez(P/'f2.npz',**sd)

