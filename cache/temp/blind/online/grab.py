import sys;sys.path.insert(0,'.')
from download import *
from keyframes import read
rows=read("hw")
a=max(v[1] for v in rows if v[0]<174)
b=min(v[1] for v in rows if v[0]>280)
print(a,b,flush=True)
with concurrent.futures.ThreadPoolExecutor(6) as pool:
 tasks=[pool.submit(fetch,'hw',f"{i}-{min(i+1750000,b)-1}",3,170) for i in range(a,b,1750000)]
 for t in tasks:t.result()
print('complete',flush=True)
