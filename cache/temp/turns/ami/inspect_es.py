"""Validate and export complete ES2003a AVI frames from AMI archive prefixes."""
from pathlib import Path
import argparse,struct,json,subprocess,time,wave
root=Path(__file__).parent.resolve()
out=root/'ES2003a'
out.mkdir(exist_ok=True)
mid='ES2003a'
def u32(h,pos):return struct.unpack_from('<I',h,pos)[0]
def read(name):
    path=root/(mid+'.'+name)
    temp=root/(path.name+'.temp')
    content=path.read_bytes() if path.is_file() else b''
    if temp.is_file() and (root/(path.name+'.head')).is_file():
        hdr=(root/(path.name+'.head')).read_text().lower()
        if f'content-range: bytes {len(content)}-' in hdr:
            content+=temp.read_bytes()
    return content
def scan(name):
    h=read(name+'.avi')
    if len(h)<5000:return None
    avih=h.index(b'avih')+8
    sh=h.index(b'strh')+8
    assert u32(h,avih)==40000 and u32(h,avih+24)==1
    assert h[sh:sh+8]==b'vidsDIVX' and (u32(h,sh+20),u32(h,sh+24))==(1,25)
    assert (u32(h,avih+32),u32(h,avih+36))==(352,288)
    movi=h.index(b'movi')
    p=movi+4
    rows=[]
    while p+8<=len(h):
        typ=h[p:p+4]; size=u32(h,p+4)
        assert typ==b'00dc',(p,typ,size)
        end=p+8+size+size%2
        if end>len(h):break
        loc=h.find(b'\x00\x00\x01\xb6',p+8,end)
        assert loc>=0 or not size,(len(rows),loc,p,size)
        frame_type=h[loc+4]>>6 if loc>=0 else -1
        rows.append((p,size,frame_type,end))
        p=end
    print(name,len(h),'bytes',len(rows),'frames',len(rows)/25,'s','B frames',sum(row[2]==2 for row in rows),'empty',sum(row[1]==0 for row in rows),flush=True)
    return h,movi,avih,sh,rows
def export(name,seconds,preview):
    h,movi,avih,sh,rows=scan(name)
    if not seconds:return
    n=seconds*25
    assert len(rows)>=n,(n,len(rows))
    select=rows[:min(n+3,len(rows))]
    assert select[0][2]==0
    index=bytearray()
    for p,size,typ,end in select:
        index.extend(struct.pack('<4sIII',b'00dc',16 if typ==0 else 0,p-movi,size))
    part=bytearray(h[:select[-1][3]])
    struct.pack_into('<I',part,movi-4,len(part)-movi)
    struct.pack_into('<I',part,avih+16,len(select))
    struct.pack_into('<I',part,sh+32,len(select))
    part.extend(b'idx1'+struct.pack('<I',len(index))+index)
    struct.pack_into('<I',part,4,len(part)-8)
    fn=(name+'-preview' if preview else name)
    source=root/(fn+'-idx.avi')
    source.write_bytes(part)
    import imageio_ffmpeg,cv2
    target=out/(fn+'.avi')
    temp=root/(fn+'-ffv1.avi')
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-xerror','-nostdin','-y','-threads','2','-i',str(source),'-map','0:v','-frames:v',str(n),'-an','-threads','2','-c:v','ffv1','-level','3','-slices','4','-pix_fmt','yuv420p','-g','1','-r','25',str(temp)]
    subprocess.run(cmd,creationflags=subprocess.CREATE_NO_WINDOW,check=True)
    args=(cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    cap=cv2.VideoCapture(str(temp),*args)
    ref=cv2.VideoCapture(str(source),*args)
    assert cap.get(5)==25 and cap.get(7)==n
    for j in range(n):
        ok,frame=cap.read();ok2,orig=ref.read()
        assert ok and ok2 and frame.shape==(288,352,3) and (orig==frame).all(),(j,ok,ok2)
        if j in (0,25,n//2,n-1) or j%125==0:
            cv2.imwrite(str(root/(fn+'-'+str(j)+'.jpg')),frame)
    cap.release();ref.release()
    temp.replace(target)
    meta={'source':f'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{mid}/video/{mid}.{name}.avi','frame_start':0,'frame_count':n,'fps':25,'source_bytes':rows[n-1][3],'verified_original_frames':n}
    (out/(fn+'.json')).write_text(json.dumps(meta,indent=2))
    print('verified',target,n,flush=True)
def mix(seconds):
    audio=read('Mix-Headset.wav')
    if len(audio)<100:return
    start=audio.index(b'data')+8
    assert u32(audio,28)==32000 and u32(audio,24)==16000
    print('mix',len(audio),'bytes',(len(audio)-start)/32000,'seconds',flush=True)
    if not seconds:return
    samples=audio[start:start+seconds*32000]
    assert len(samples)==seconds*32000
    with wave.open(str(out/'mix.wav'),'wb') as f:
        f.setparams((1,2,16000,0,'NONE','not compressed'));f.writeframes(samples)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('names',nargs='*')
    ap.add_argument('-s',type=int,default=0)
    ap.add_argument('--preview',action='store_true')
    a=ap.parse_args()
    for name in a.names or ['Closeup1','Closeup2','Closeup3','Closeup4','mix']:
        if name=='mix':mix(a.s)
        elif read(name+'.avi'):export(name,a.s,a.preview)
