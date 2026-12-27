from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from grablow import *
mid='ES2003a'
base=f'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{mid}/'
for name in sys.argv[1:]:
    audio=name=='mix'
    file=mid+'.'+('Mix-Headset.wav' if audio else name+'.avi')
    url=base+('audio/' if audio else 'video/')+file
    print(time.strftime('%H:%M:%S'),'request',url,flush=True)
    get(url,file,0,2700000 if audio else 3200000)
    print(time.strftime('%H:%M:%S'),'got',file,flush=True)
