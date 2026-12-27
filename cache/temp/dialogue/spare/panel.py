from pathlib import Path
import subprocess,sys,time
root=Path(__file__).parent.resolve()
name="open_research_knowledge_management_panel.mp4"
urls=['https://mirrors.dotsrc.org/fosdem/2022/D.research/','https://mirror.as35701.net/video.fosdem.org/2022/D.research/','https://ftp.belnet.be/mirror/FOSDEM/video/2022/D.research/']
def fetch(idx,a,b):
 target=root/('chunk'+str(idx)+'.bin')
 expected=b-a+1
 for j in range(5):
  n=target.stat().st_size if target.exists()else 0
  if n==expected:return
  url=urls[(idx+j)%3]+name
  sub=target.with_suffix('.tmp');hdr=target.with_suffix('.hdr')
  sub.unlink(missing_ok=True)
  cmd=['curl.exe','-fsSL','--ssl-revoke-best-effort','--max-time','135','--connect-timeout','12','--range',f'{a+n}-{b}',url,'-D',str(hdr),'-o',str(sub)]
  proc=subprocess.run(cmd,creationflags=subprocess.CREATE_NO_WINDOW,capture_output=True)
  print(idx,n,proc.returncode,proc.stderr[:120],flush=True)
  if sub.exists() and f'content-range: bytes {a+n}-{b}/120085556' in hdr.read_text().lower() and 0<sub.stat().st_size<=expected-n:
   with target.open("ab") as f:f.write(sub.read_bytes())
   if target.stat().st_size==expected:
    print(idx,target.stat().st_size,'ok',flush=True)
    return
  time.sleep(2)
 raise RuntimeError(idx)
from concurrent.futures import ThreadPoolExecutor
if __name__=='__main__':
 start=86500000;end=97800000;n=3
 points=[start+round((end-start)*i/n)for i in range(n+1)]
 with ThreadPoolExecutor(3)as pool:
  jobs=[pool.submit(fetch,i,a,b-1)for i,(a,b)in enumerate(zip(points,points[1:]))]
  for i,r in enumerate(jobs):
   r.result()
   with (root/'sparse.mp4').open('r+b')as f:
    f.seek(points[i]);f.write((root/('chunk'+str(i)+'.bin')).read_bytes())
 print('complete',flush=True)
