from configs.local import CACHE
from urllib.request import Request,urlopen
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time,sys,threading
folder=CACHE/'temp'/'field'
def get(key):
    mid,name,mb=key.split(':')
    tail='audio/'+mid+'.'+name+'.wav' if name.startswith(('Mix','Array','Headset')) else 'video/'+mid+'.'+name+'.avi'
    out=folder/Path(tail).name
    if name=='audio':tail='audio/';out=folder/(mid+'.html')
    size=round(float(mb)*1e6)
    retry=0
    while retry<12:
        a=out.stat().st_size if out.exists() else 0
        if a>=size:return
        b=min(size,a+29999999)-1
        try:
            t=time.time()
            url="https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/"+mid+"/"+tail
            with urlopen(Request(url,headers={'Range':f'bytes={a}-{b}'} if name!='audio' else {}),timeout=30) as res:
                if name!='audio':
                    assert res.headers['Content-Range'].startswith(f'bytes {a}-'),res.headers
                with out.open('ab') as f:
                    while block:=res.read(32768): f.write(block)
                print(out.name,out.stat().st_size,round(time.time()-t,2),flush=True)
                if name=='audio':return
        except Exception as e:
            print(key,a,str(e)[:100],flush=True)
            retry+=1
            time.sleep(min(9,retry*2))
with ThreadPoolExecutor(1) as p:list(p.map(get,sys.argv[1:]))


