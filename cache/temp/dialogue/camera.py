from pathlib import Path
import sys
root=Path('cache/temp/dialogue').resolve(); dest=root/'c3'
dest.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'alt'))
import grab
grab.root=dest
from grab import get,mid,base,u32
import struct,subprocess,time
src=(root/'c3.low').read_bytes()
movi=src.index(b'movi')
idx=movi+u32(src,movi-4)
url=base+'video/IS1000a.Closeup3.avi'
o=450*25;limit=572*25
code=get(url,'c3idx',idx+8+o*16,16*(limit-o))
print(code[:24],flush=True)
rows=list(struct.iter_unpack('<4sIII',code)); first=470*25;last=570*25
start=max(n for n,row in enumerate(rows,o) if row[1]&16 and n<=first)
stop=last+3
rows=rows[start-o:stop-o];assert len(rows)==stop-start
a=rows[0][2];b=rows[-1][2]+8+rows[-1][3]+rows[-1][3]%2
print(start,stop,a,b,flush=True)
key='c3data'
data=get(url,key,a,b-a+movi+16,18)
off=data[:movi+16].find(rows[0][0]+struct.pack('<I',rows[0][3]))
print('index origin',off,flush=True)
assert off>=0
frames=data[off:off+b-a]
keys=bytearray()
for typ,fl,pts,sz in rows:
 p=pts-a
 assert frames[p:p+4]==typ and u32(frames,p+4)==sz,(p,typ,sz,frames[p:p+8])
 keys.extend(struct.pack('<4sIII',typ,fl,p+4,sz))
header=bytearray(src[:movi+4])
struct.pack_into('<I',header,movi-4,len(frames)+4)
struct.pack_into('<I',header,header.index(b'avih')+8+16,len(rows))
struct.pack_into('<I',header,header.index(b'strh')+8+32,len(rows))
new=header+frames+b'idx1'+struct.pack('<I',len(keys))+keys
struct.pack_into('<I',new,4,len(new)-8)
path=dest/'key.avi'
path.write_bytes(new)
import imageio_ffmpeg
out=root/'alt/Closeup3.avi'
cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','warning','-nostdin','-y','-threads','2','-i',str(path),'-vf',f'trim=start_frame={first-start}:end_frame={last-start},setpts=N/(25*TB)','-an','-threads','3','-c:v','ffv1','-level','3','-slices','4','-pix_fmt','yuv420p','-g','1','-r','25',str(out)]
subprocess.run(cmd,creationflags=subprocess.CREATE_NO_WINDOW,check=True)
print('done',out.stat().st_size)
