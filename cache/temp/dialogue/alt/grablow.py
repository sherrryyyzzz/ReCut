from pathlib import Path
import struct,subprocess,concurrent.futures as cf,time,sys,os,json
root=Path(__file__).parent.resolve()
mid='IS1000a'
base=f'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{mid}/'
def u32(d,i):return struct.unpack_from('<I',d,i)[0]
def get(url,key,start,length,retries=10):
    path=root/key
    p=path.with_suffix(path.suffix+'.temp')
    if path.exists() and path.stat().st_size==length:return path.read_bytes()
    for i in range(retries):
        local=path.stat().st_size if path.exists() and path.stat().st_size<length else 0
        headers=root/(key+'.head')
        a=start+local; b=start+length-1
        cmd=['curl.exe','--fail','--silent','--show-error','--location','--max-time','360','--connect-timeout','10','--range',f'{a}-{b}','-o',str(p),'-D',str(headers),url]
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
        time.sleep(205 if proc.returncode==22 else 6)
    raise RuntimeError(key)
def work(name):
    shot=mid+'.'+name+'_orig.avi'
    header=(root/shot).read_bytes()
    fps=1e6/u32(header,header.index(b'avih')+8)
    assert fps==25
    movi=header.index(b'movi')
    idx=movi+u32(header,movi-4)
    url=base+'video/'+shot
    # read a short portion of idx1 around the requested source frames
    o,limit=450*25,572*25
    i=get(url,name+'.idx',idx+8+o*16,16*(limit-o))
    rows=list(struct.iter_unpack('<4sIII',i))
    print(name,'index',rows[0],rows[-1],[(o+j,sz,fl)for j,(k,fl,a,sz) in enumerate(rows) if fl&0x10][:8],flush=True)
    return i
def audio():
    filename=mid+'.Mix-Headset.wav'
    data=(root/filename).read_bytes()
    ri=data.index(b'data')
    assert u32(data,28)==32000
    raw=get(base+'audio/'+filename,'mix.pcm',ri+8+470*32000,100*32000)
    import wave
    with wave.open(str(root/'mix.wav'),'wb') as wav:
        wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(16000)
        wav.writeframes(raw)
if __name__=='__main__':
    jobs=sys.argv[1:] or ['C','Closeup1','Closeup2','mix','Closeup3','Closeup4']
    with cf.ThreadPoolExecutor(2) as pool:
        for r in cf.as_completed([pool.submit(work,j) if j!='mix' else pool.submit(audio)for j in jobs]):r.result()
