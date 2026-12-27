import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from grablow import *
def data_for(name):
    filename=mid+'.'+name+'.avi';url=base+'video/'+filename
    src=get(url,name+'.low.start',0,16000)
    movi=src.index(b'movi')
    idx=movi+u32(src,movi-4)
    assert u32(src,src.index(b'avih')+8)==40000 and u32(src,src.index(b'avih')+8+24)==1
    index=get(url,name+'.low.idx1',idx+8+450*25*16,(552-450)*25*16)
    rows=list(struct.iter_unpack('<4sIII',index))
    o=450*25;first=470*25;last=550*25
    start=max(n for n,row in enumerate(rows,o) if row[1]&16 and n<=first)
    stop=last+3
    rows=rows[start-o:stop-o]
    assert len(rows)==stop-start
    a=rows[0][2];b=rows[-1][2]+8+rows[-1][3]+rows[-1][3]%2
    startByte=a; endByte=b+movi+16
    size=endByte-startByte
    print(name,'downloading',first,start,stop,size,flush=True)
    span=29999999
    frames=b''.join(get(url,name+f'.low.data{part}',off,min(endByte-off,span)) for part,off in enumerate(range(startByte,endByte,span)))
    offset=frames[:movi+16].find(rows[0][0]+struct.pack('<I',rows[0][3]))
    print(name,'index origin',offset,flush=True)
    assert offset>=0
    frames=frames[offset:offset+b-a]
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
    path=root/(name+'-key.avi')
    path.write_bytes(new)
    (root/(name+'.json')).write_text(json.dumps(dict(name=name,url=url,first=first,last=last-1,key=start,idx_start=a+offset,idx_end=b+offset),indent=2))
    import imageio_ffmpeg
    out=root/(name+'.avi')
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','warning','-nostdin','-y','-threads','2','-i',str(path),'-vf',f'trim=start_frame={first-start}:end_frame={last-start},setpts=N/(25*TB)','-an','-threads','3','-c:v','ffv1','-level','3','-slices','4','-pix_fmt','yuv420p','-g','1','-r','25',str(out)]
    proc=subprocess.run(cmd,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
    print(name,'render',proc.returncode,proc.stderr[:400],flush=True)
    proc.check_returncode()
    import cv2
    cap=cv2.VideoCapture(str(out),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    assert cap.get(5)==25 and cap.get(7)==2000
    for n in [0,1000,1999]:
        cap.set(1,n)
        ok,picture=cap.read()
        assert ok
        cv2.imwrite(str(root/(name+'-'+str(n)+'.jpg')),cv2.resize(picture,(360,270)))
    cap.release()
    print(name,'OK',out.stat().st_size,flush=True)
if __name__=='__main__':
    import wave
    raw=(root.parent.parent/'dialogue'/'alt'/'mix.pcm').read_bytes()[:32000*80]
    assert len(raw)==32000*80
    with wave.open(str(root/'mix-80s.wav'),'wb') as f:
        f.setparams((1,2,16000,0,'NONE','not compressed')); f.writeframes(raw)
    for name in sys.argv[1:]:data_for(name)
