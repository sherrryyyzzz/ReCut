from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request,urlopen
import time,sys
base=Path(__file__).resolve().parent
def fetch(key):
    name,amount=key.split(':')
    dst=base/(name+('.wav' if 'audio' in name else '.avi'))
    if 'audio' in name: tail="audio/ES2002a."+name[5:]+".wav"
    else:tail='video/ES2002a.'+name.removeprefix('small')+('' if name.startswith('small') else '_orig')+'.avi'
    url='https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2002a/'+tail
    for _ in range(35):
        first=dst.stat().st_size if dst.exists() else 0
        last=min(first+6999999,int(amount)-1)
        if last<first: break
        t=time.time()
        try:
            with urlopen(Request(url,headers={"Range":f"bytes={first}-{last}"}),timeout=55) as r:
                assert r.getheader('Content-Range','').startswith(f'bytes {first}-{last}/'),r.headers
                with dst.open("ab") as f:
                    while data:=r.read(32768):f.write(data)
            print(name,dst.stat().st_size,round(time.time()-t,1),flush=True)
        except Exception as exc:
            print('retry',name,exc,flush=True)
            time.sleep(5)
with ThreadPoolExecutor(2) as pool:
    list(pool.map(fetch,sys.argv[1:]))
