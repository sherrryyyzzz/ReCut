from pathlib import Path
from scripts import turn_meeting as tm
from algorithms.optimization import dialogue as d
from unittest.mock import patch
import cv2,numpy as np
cv2.setNumThreads(2)
W=Path('cache/temp/independent').resolve()
for name,src in [('online','blind/online'),('ami','turns/session'),('panel','dialogue/meeting'),('de','turns/studio')]:
 f=W.parent/src
 tm.WORK=f.parent
 doc=tm.load('seat',f)
 def observe(group,signals,voice,similarity):
    np.savez_compressed(W/(name+'.npz'),similarity=similarity,voice=voice)
    tm.write(W/(name+'-signals.json'),signals)
 with patch.object(d,'_apply',observe):
    tm.edit(doc)
 print(name,flush=True)
