from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from grablow import *
def metadata(name):
    url=base+'video/'+mid+'.'+name+'.avi'
    path=root/(name+'.low.start')
    src=path.read_bytes() if path.is_file() else get(url,path.name,0,5000)
    movi=src.index(b'movi')
    idx=movi+u32(src,movi-4)
    assert u32(src,src.index(b'avih')+8)==40000 and u32(src,src.index(b'avih')+8+24)==1
    index=get(url,name+'.low.idx1',idx+8+450*25*16,(552-450)*25*16)
    rows=list(struct.iter_unpack('<4sIII',index))
    print(name,rows[:2],flush=True)
    o=450*25
    for first,last in [(470,550),(470,540),(495,540),(500,540),(505,536)]:
        key=max(n for n,row in enumerate(rows,o) if row[1]&16 and n<=first*25)
        x=rows[key-o][2]
        y=rows[last*25+3-o][2]
        print(name,first,last,key/25,x,y,y-x,flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:metadata(name)
