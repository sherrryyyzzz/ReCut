from pathlib import Path
import time,sys,concurrent.futures,struct
from urllib.request import Request,urlopen
root=Path(__file__).parent
def test(key):
    mid,t,sz = key.split(':')
    file=f'{mid}.{t}.'+('wav' if t.startswith(('Headset','Mix','Array')) else 'avi')
    tail=('audio/' if file.endswith('.wav') else 'video/')+file
    url=f"https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{mid}/{tail}"
    a,b=map(int,sz.split('-')) if '-' in sz else (0,int(sz)-1)
    started=time.time()
    try:
        with urlopen(Request(url,headers={'Range':f'bytes={a}-{b}'}),timeout=24) as res:
            r=res.headers.get("Content-Range","")
            data=res.read(b-a+1)
            if a==0:
                extra=(struct.unpack_from('<14I',data,data.index(b'avih')+8)[:11] if file.endswith(".avi") else struct.unpack("<I",data[28:32]))
            else:extra="offset"
            (root/(file+(f'.{a}' if a else ''))).write_bytes(data)
            print(key,r,len(data),round(time.time()-started,1),extra,flush=True)
    except Exception as e:print(key,str(e)[:150],flush=True)
with concurrent.futures.ThreadPoolExecutor(2) as p:list(p.map(test,sys.argv[1:]))
