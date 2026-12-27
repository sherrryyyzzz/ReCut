from pathlib import Path
import subprocess,sys,re
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from atoms import *
n=sys.argv[2]
cmd=sys.argv[1]
body=Path(n+'.bin').read_bytes()
hdr=Path(n+'.hdr').read_text()
sep=b'--'+re.search('boundary=(\\d+)',hdr).group(1).encode()
for block in body.split(sep)[1:-1]:
 hd,payload=block.split(b'\r\n\r\n',1)
 a,b=map(int,re.search(rb'bytes (\d+)-(\d+)/',hd).groups())
 data=payload[:b-a+1]
 with Path('sparse.mp4').open('r+b')as f:f.seek(a);f.write(data)
 time=times[idx.index(a)]
 out=f'{n}_{time:07.2f}.jpg'
 subprocess.run([cmd,'-v','quiet','-ss',f'{time+.07:.4f}','-i','sparse.mp4','-threads','1','-an','-vf','scale=360:202','-frames:v','1','-y',out],creationflags=subprocess.CREATE_NO_WINDOW)
 print(out,Path(out).exists())

