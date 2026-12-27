from pathlib import Path
import struct,subprocess,concurrent.futures as cf,time,sys,os,json
root=Path(__file__).parent.resolve()
mid='IS1000a'
base=f'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{mid}/'
def u32(d,i):return struct.unpack_from('<I',d,i)[0]
until=(root/'probe.dat').stat().st_mtime+1000
def get(url,key,start,length,retries=3):
    path=root/key
    p=path.with_suffix(path.suffix+'.temp')
    if path.exists() and path.stat().st_size==length:return path.read_bytes()
    for i in range(retries):
        if time.time()>until:raise TimeoutError(key)
        local=path.stat().st_size if path.exists() and path.stat().st_size<length else 0
        headers=root/(key+'.head')
        a=start+local; b=start+length-1
        cmd=['curl.exe','--fail','--silent','--show-error','--location','--max-time',str(min(285,max(1,int(until-time.time())))),'--connect-timeout','10','--range',f'{a}-{b}','-o',str(p),'-D',str(headers),url]
        p.unlink(missing_ok=True)
        t=time.perf_counter()
        proc=subprocess.run(cmd,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
        if p.exists() and (f'content-range: bytes {a}-' in headers.read_text().lower()) and 0<p.stat().st_size<=length-local:
            with path.open('ab' if local else 'wb') as fp:fp.write(p.read_bytes())
            p.unlink()
            if path.stat().st_size==length:
                print(key,'ok',a,b,round(time.perf_counter()-t,1),flush=True)
                return path.read_bytes()
        print(key,'retry',i+1,proc.returncode,proc.stderr[:100],flush=True)
        if i<retries-1 and time.time()<until-7:time.sleep(min(max(0,until-time.time()-4),75 if proc.returncode==22 else 7))
    raise RuntimeError(key)


