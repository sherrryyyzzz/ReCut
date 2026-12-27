from pathlib import Path
import sys,struct
def read(key):
 d=Path(key+'.-1550000.data').read_bytes()
 d=d[d.index(b'moov')-4:]
 def u(i):return struct.unpack_from('>I',d,i)[0]
 def rows(tag,n):
  i=d.index(tag)+8
  return [struct.unpack_from('>'+'I'*n,d,i+4+j*4*n) for j in range(u(i))]
 stco=[v[0]for v in rows(b'stco',1)]
 stsc=rows(b'stsc',3)
 stss=[v[0]-1 for v in rows(b'stss',1)]
 stts=rows(b'stts',2)
 i=d.index(b'stsz')+12
 sz=struct.unpack_from('>'+str(u(i))+'I',d,i+4)
 idx=[];k=0
 stsc+=[(len(stco)+1,0,0)]
 for (a,n,z),(b,*rest) in zip(stsc,stsc[1:]):
  for j in range(a-1,b-1):
   offset=stco[j]
   for _ in range(n):
    idx.append(offset);offset+=sz[k];k+=1
 scale=u(d.index(b'mdhd')+16)
 t=0;times=[]
 for length,delta in stts:
  for _ in range(length):
   times.append(t/scale);t+=delta
 return [(times[f],idx[f],sz[f],f) for f in stss]
if __name__=='__main__':
 for key in sys.argv[1:]:
  r=read(key);print(key,len(r),r[:7],r[7::10],r[-5:])
