import cv2,numpy as np,sys,time
cv2.setNumThreads(1)
cap=cv2.VideoCapture('panel96-cfr.mp4',cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,3])
stats=[]
ts=time.monotonic()
for n in range(2400):
 ok,im=cap.read()
 if not ok:break
 base=cv2.resize(cv2.cvtColor(im[30:546,304:976],cv2.COLOR_BGR2GRAY),(112,86),interpolation=cv2.INTER_AREA).astype(np.float32)
 views=np.stack([cv2.cvtColor(im[126+124*i:212+124*i,1146:1258],cv2.COLOR_BGR2GRAY)for i in range(4)]).astype(np.float32)
 a=(views-views.mean((1,2),keepdims=True));b=base-base.mean()
 corr=(a*b).mean((1,2))/(views.std((1,2))*base.std()+.0001)
 diff=np.abs(views-base)
 mae=diff.mean((1,2)); mi=np.abs(views.mean((1,2))-base.mean())
 stats.append([n,*corr,*mae,*mi,base.mean(),base.std()])
 if n in [5,200,406,424,504,701,1495,1524,1578,1650,2098,2399]:
  best=np.argmax(corr)
  print(n, 'ABCD'[best],corr.round(3),mae.round(1),mi.round(1),np.round([base.mean(),base.std()],1),flush=True)
  src=cv2.resize(cv2.cvtColor(im[:636,226:1054],cv2.COLOR_BGR2GRAY),(138,106),interpolation=cv2.INTER_AREA)
  reg=cv2.matchTemplate(src,views[best].astype(np.uint8),cv2.TM_CCOEFF_NORMED)
  print('reg',cv2.minMaxLoc(reg)[1::2],flush=True)
cap.release()
x=np.array(stats)
np.save("rawcor.npy",x)
print('elapsed',time.monotonic()-ts)
