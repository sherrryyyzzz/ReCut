"""One AMI request at a time. End once at least 85 seconds of complete AVI packets arrive."""
from pathlib import Path
import sys,time,json,struct,subprocess
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from inspect_es import root,mid,read,u32,scan,export,mix,out
base=f'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{mid}/'
def completed(h):
    if len(h)<5000:return 0
    p=h.index(b'movi')+4
    n=0
    while p+8<=len(h):
        size=u32(h,p+4)
        assert h[p:p+4]==b'00dc'
        p+=8+size+size%2
        if p>len(h):break
        n+=1
    return n
def download(name):
    audio=name=='mix'
    file=mid+'.'+('Mix-Headset.wav' if audio else name+'.avi')
    url=base+('audio/' if audio else 'video/')+file
    path=root/file
    temp=root/(file+'.temp')
    headers=root/(file+'.head')
    if temp.is_file() and temp.stat().st_size:
        previous=read(file.split('.',1)[1])
        assert len(previous)==temp.stat().st_size+(path.stat().st_size if path.exists() else 0)
        path.write_bytes(previous)
        temp.unlink()
    for attempt in range(3):
        h=path.read_bytes() if path.is_file() else b''
        threshold=2700000 if audio else 85*25
        count=len(h) if audio else completed(h)
        if count>=threshold or (not audio and count>=80*25+3):
            print(name,'ready',count,flush=True);return
        a=len(h)
        b=2699999 if audio else 5800000-1
        if not a<=b:raise RuntimeError(file)
        print(time.strftime('%H:%M:%S'),'request',url,a,b,flush=True)
        cmd=['curl.exe','--fail','--silent','--show-error','--location','--max-time','450','--connect-timeout','15','--range',f'{a}-{b}','-o',str(temp),'-D',str(headers),url]
        proc=subprocess.Popen(cmd,creationflags=subprocess.CREATE_NO_WINDOW)
        last=-1
        while proc.poll() is None:
            time.sleep(2)
            if temp.is_file() and temp.stat().st_size>0:
                r=read(file.split('.',1)[1])
                count=len(r) if audio else completed(r)
                value=count//32000 if audio else count//25
                if value//15!=last:
                    print(time.strftime('%H:%M:%S'),file,len(r),value,'s',flush=True)
                    last=value//15
                if count>=threshold:
                    if not audio and proc.poll() is None:proc.terminate()
                    break
        rc=proc.wait()
        if temp.is_file() and temp.stat().st_size:
            r=read(file.split('.',1)[1])
            assert len(r)==a+temp.stat().st_size
            path.write_bytes(r)
            temp.unlink()
            count=len(r) if audio else completed(r)
            print(time.strftime('%H:%M:%S'),file,'stored',len(r),count,flush=True)
            if count>=threshold or (not audio and count>=80*25+3):return
        print(file,'retry',attempt,rc,flush=True)
        if attempt<2:time.sleep(85 if rc==22 else 15)
    raise RuntimeError(file)
def convert(name):
    if name=='mix':mix(80)
    elif not (out/(name+'.json')).is_file():export(name,80,False)
if __name__=='__main__':
    jobs=sys.argv[1:] or ['Closeup1','Closeup4','mix','Closeup2','Closeup3']
    errors=[]
    import concurrent.futures as futures
    with futures.ThreadPoolExecutor(1) as pool:
        checks=[]
        for name in jobs:
            try:
                download(name)
                checks.append(pool.submit(convert,name))
            except Exception as exc:
                print(name,'failed',repr(exc),flush=True);errors.append(name)
                break
        for job in checks:job.result()
    if errors:raise RuntimeError(errors)



