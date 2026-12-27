from pathlib import Path
import subprocess,re,sys,time,concurrent.futures
mirrors=['https://mirrors.dotsrc.org/fosdem/2022/D.research/','https://mirror.as35701.net/video.fosdem.org/2022/D.research/','https://ftp.belnet.be/mirror/FOSDEM/video/2022/D.research/','https://video.fosdem.org/2022/D.research/']
files={'data':'open_research_open_data_panel.mp4','hw':'open_research_open_hardware.mp4'}
def fetch(key,interval,i=0,timeout=45):
 file=files[key]; tag=f'{key}.{interval}'
 for n in range(3):
  url=mirrors[(n+i)%len(mirrors)]+file
  header=Path(tag+'.hdr');data=Path(tag+'.data')
  args=['curl.exe','--ssl-revoke-best-effort','-fsSL','-D',str(header),'-o',str(data),'--range',interval,'--max-time',str(timeout),'--connect-timeout','7',url]
  p=subprocess.run(args,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
  h=header.read_text() if header.exists() else ''
  m=re.search(r'content-range: bytes (\d+)-(\d+)/(\d+)',h.lower())
  if m and data.exists():
   a,b,total=map(int,m.groups())
   if data.stat().st_size==b-a+1 and ((interval.startswith('-') and b==total-1) or str(a)==interval.split('-')[0]):
    print(tag,url,total,flush=True)
    Path(tag+'.url').write_text(url)
    with Path(key+'.mp4').open('r+b' if Path(key+'.mp4').exists() else 'w+b') as out:
     out.truncate(total);out.seek(a);out.write(data.read_bytes())
    return
  print('err',tag,url,p.stderr[:120],m,flush=True)
 raise RuntimeError(tag)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(5) as pool:
  tasks=[pool.submit(fetch,k,r,(i+j)%3,20) for i,k in enumerate(files) for j,r in enumerate(['0-320000','-1550000'])]
  for t in tasks:t.result()
