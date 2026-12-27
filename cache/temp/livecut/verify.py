from cache.temp.livecut.screen import *
import numpy as np
def frames(src):
    capture=cv2.VideoCapture(str(src))
    while True:
        ok,img=capture.read()
        if not ok:break
        small=cv2.resize(cv2.cvtColor(img[55:403,15:625],cv2.COLOR_BGR2GRAY),(70,40),interpolation=cv2.INTER_AREA)
        yield small
    capture.release()
main,alt=(list(frames(folder/v[-1])) for v in sources)
cmp=list(frames(OUT/files['result']))
assert len(cmp)==1950
bad=[]
used=0
losses=[]
for i,pic in enumerate(cmp):
    t=i/30
    current=next(r for r in reversed(grid) if t+56+.0001>=r[0])
    switch=current[1] in ('W','C')
    used+=switch
    j=min(len(main)-1,round(t*25))
    # Test the rendered shot against both original tracks at the same timestamp.
    def loss(src):
        return min(cv2.absdiff(pic,src[k]).mean() for k in range(max(0,j-1),min(len(src),j+2)))
    target,other= (alt,main) if switch else (main,alt)
    good=loss(target)
    losses.append(good)
    if good>=loss(other) or good>14:bad.append((i,round(t,3),round(float(good),2),round(float(loss(other)),2)))
print('frames',len(cmp),'replaced',used,'kept',len(cmp)-used,'MAE mean/worst',np.mean(losses),max(losses),'suspicious frames',len(bad),bad[:22])
print('sizes',[(k,engine._probe(OUT/v)) for k,v in files.items()])
