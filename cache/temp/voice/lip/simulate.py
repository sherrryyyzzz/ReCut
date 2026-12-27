from pathlib import Path
import numpy as np,cv2
from contextlib import redirect_stdout
from unittest.mock import patch
import io
from scripts import independent_meeting as m,turn_meeting as tm
from scripts.score_turns import score,recognition
s=tm.dialogue.dialogue_signal
P=Path(__file__).parent
cv2.setNumThreads(1)
doc=tm.load('seat',m.FOLDER)
tm.WORK=m.WORK
labels=tm.read(m.OUT/'labels.json')
base=tm.read(P.parent/'base-signals.json')
voice=s._voice_track(doc,m.FOLDER)
cue=np.load(P.parent/'base.npz')
print(cue.files)
sim=cue[cue.files[0]]
print(sim.shape)
data=dict(np.load(P/'data.npz'))
feat=dict(np.load(P/'f2.npz'))
def check(ver):
 allp={}
 for who in "ABCD":
  r=feat[who].T
  raw=data[who+"s"]
  baseval=r[0]
  noise=np.maximum.reduce((baseval*.91,r[5]*.48,np.maximum(r[9]*.125,.8)))
  adjust=np.clip((.65*r[11]+.35*r[4]-noise)/1.0,0,.82)
  dim=(r[8]<48)&(r[9]<11)&(r[9]>2.5)
  vals=np.where(dim,np.where(baseval>3,0,adjust),raw) if ver else raw
  if ver>=2:
   vals=np.where(dim & (r[8]<43),np.where(baseval>2.6,0,adjust),raw)
  if ver>=3:
   vals=np.where(dim & (r[8]<43),np.where(baseval>2.6,0,adjust),np.minimum(raw,np.clip((r[10]-np.maximum(2.5,r[6]*.8))/4.5,0,1)))
  if ver>=4:
   vals=np.where(dim & (r[8]<43),np.where(baseval>2.6,0,adjust),np.minimum(raw,np.clip((r[10]-np.maximum(2.5,r[6]*.8))/4.5,0,1)))
   vals=np.where((r[8]>55)&(r[8]<116)&(r[9]>12),np.maximum(vals,np.clip((r[10]-np.maximum.reduce((r[6]*.68,baseval*1.8,r[9]*.195)))/6,0,1)),vals)
  allp[who]=dict(zip(np.round(data[who+'t'],4),vals))
 signals={}
 for shot in doc['shots']:
  ident=shot['id']
  if ident not in base:continue
  when=shot['start']
  seat="BACD"[int(shot['video'][-1])-1]
  rows=[(t,x+w*.5,y+h*.5,h,allp[seat].get(round(t+when,4))) for t,x,y,w,h in s._observations(shot)]
  cues=s._summarize(rows,when,shot['end']-when,voice)
  for q,bb in zip(cues["windows"],base[ident]["windows"]):
   q["reaction"]=bb["reaction"]
  if ver==0:assert cues["windows"]==base[ident]["windows"],(ident,cues["windows"][:2],base[ident]["windows"][:2])
  signals[ident]=cues
 with patch.object(s,'extract',return_value=signals),patch.object(tm.dialogue.dialogue_turns,'affinities',return_value=sim),redirect_stdout(io.StringIO()):
  _,info=tm.edit(doc)
  hold=tm.interrupted(doc)
 sc=score(labels,info)
 print(ver,[sc["speaker"]["pct"],recognition(labels["exclusive"],hold)["pct"]],[v["pct"] for v in sc["each_speaker"].values()],[sc[k] for k in ("matched_pct","full_reactions","padded_reactions","brief_hits","inside_turn","cuts")],flush=True)
for ver in range(5):
 check(ver)

