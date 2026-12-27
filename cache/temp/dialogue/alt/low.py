import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from grab import *
def meta(name):
 shot=mid+'.'+name+'.avi'
 url=base+'video/'+shot
 src=get(url,name+'.low.start',0,16000,retries=2)
 movi=src.index(b'movi')
 idx=movi+u32(src,movi-4)
 avih=src.index(b'avih')
 print(name,'header',src[:12],movi,idx,src[movi:movi+20],struct.unpack_from('<14I',src,avih+8)[:11],src[src.index(b'strh'):src.index(b'strh')+72],flush=True)
 z=get(url,name+'.low.idx',idx,8+40*16,retries=2)
 print(name,'index',z[:100],flush=True)
if __name__=='__main__':
 for name in sys.argv[1:]:meta(name)

