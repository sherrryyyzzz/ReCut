from pathlib import Path
import struct,sys
p=Path('sparse.mp4')
d=p.read_bytes()[119252412:]
def u(i):return struct.unpack_from('>I',d,i)[0]
def entries(tag,n):
 i=d.index(tag)+8
 return [struct.unpack_from('>'+'I'*n,d,i+4+j*4*n)for j in range(u(i))]
stco=[v[0]for v in entries(b'stco',1)]
stsc=entries(b'stsc',3)
stss=[v[0]-1 for v in entries(b'stss',1)]
stts=entries(b'stts',2)
i=d.index(b'stsz')+12
sz=struct.unpack_from('>'+str(u(i))+'I',d,i+4)
idx=[];k=0
for begin,count,z in stsc:pass
stsc+=[(len(stco)+1,0,0)]
for (a,n,z),(b,*rest) in zip(stsc,stsc[1:]):
 for j in range(a-1,b-1):
  offset=stco[j]
  for _ in range(n):
   idx.append(offset);offset+=sz[k];k+=1
t=0;times=[]
for length,delta in stts:
 for _ in range(length):
  times.append(t/12800);t+=delta
if __name__=='__main__':
 print(stss[:10],len(stss),len(sz),len(times))
 for f in stss[:17]+stss[17::8]:print(f,times[f],idx[f],sz[f])

