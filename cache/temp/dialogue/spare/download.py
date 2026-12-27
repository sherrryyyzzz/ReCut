from pathlib import Path
from urllib.request import Request,urlopen
import sys,time
root=Path(__file__).parent
def get(url,dest,a,b):
 f=root/dest
 for n in range(5):
  pos=f.stat().st_size if f.exists() else 0
  if pos==b-a+1:return
  try:
   with urlopen(Request(url,headers={'Range':f'bytes={a+pos}-{b}'}),timeout=30) as r:
    print(r.geturl(),r.status,r.headers.get('content-range'),flush=True)
    assert r.headers.get('content-range','').startswith(f'bytes {a+pos}-')
    (root/(dest+'.head')).write_text(str(r.headers))
    with f.open('ab') as stream:
     while chunk:=r.read(65536):
      stream.write(chunk)
    print('ok',dest,f.stat().st_size,flush=True)
    return
  except Exception as e:print(n,e,flush=True);time.sleep(2*(n+1))
 raise RuntimeError(dest)
if __name__=='__main__':get(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))

