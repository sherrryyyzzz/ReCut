"""Verify one-to-one AMI source alignment, independent of evaluation labels."""
from pathlib import Path
import hashlib,struct,json,wave
root=Path(__file__).parent.resolve()
mid='ES2003a'
out=root/mid
base=f'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{mid}/'
def u(d,p):return struct.unpack_from('<I',d,p)[0]
def sha(d):return hashlib.sha256(d).hexdigest()
def stream_info(h):
    s=h.index(b'strh')+8
    v=h.index(b'avih')+8
    return dict(fourcc=h[s+4:s+8].decode('ascii'),fps=u(h,s+24)/u(h,s+20),frame_start=u(h,s+28),frames=u(h,s+32),width=u(h,v+32),height=u(h,v+36))
report={'meeting':mid,'interval_seconds':[0,80],'interval_type':'half-open','video':[],'note':'Aligned at frame 0 and PCM sample 0. Complete video frames in each archive prefix are stored in the original packet order. The expected duration applies to the excerpt, not the entire source archive.'}
for camera in range(1,5):
    name=f'Closeup{camera}'
    metadata=out/(name+'.json')
    if not metadata.exists():continue
    meta=json.loads(metadata.read_text())
    filename=mid+'.'+name+'.avi'
    b=(root/filename).read_bytes()
    rebuilt=(root/(name+'-idx.avi')).read_bytes()
    video=(out/(name+'.avi')).read_bytes()
    src=stream_info(b)
    dst=stream_info(video)
    assert src['fps']==dst['fps']==25 and src['frame_start']==dst['frame_start']==0
    assert src['width']==dst['width']==352 and src['height']==dst['height']==288
    assert dst['frames']==meta['frame_count']==meta['verified_original_frames']==2000
    i=b.index(b'movi')+4
    j=rebuilt.index(b'movi')+4
    n=meta['source_bytes']-i
    assert b[i:i+n]==rebuilt[j:j+n]
    assert meta['source']==base+'video/'+filename
    report['video'].append(dict(name=name,source=meta['source'],source_stream=src,clip_stream=dst,verified_packet_bytes=n,verified_decoded_frames=meta['verified_original_frames'],sha256_original_video_packets=sha(b[i:i+n]),sha256_avi=sha(video)))
print('video',len(report['video']),flush=True)
if (out/'mix.wav').exists():
    filename=mid+'.Mix-Headset.wav'
    data=(root/filename).read_bytes()
    assert struct.unpack_from('<HHIIHH',data,20)==(1,1,16000,32000,2,16)
    i=data.index(b'data')+8
    with wave.open(str(out/'mix.wav'),'rb') as w:
        assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(1,2,16000,1280000)
        pcm=w.readframes(w.getnframes())
    assert pcm==data[i:i+2560000]
    report['audio']=dict(source=base+'audio/'+filename,sample_rate=16000,channels=1,pcm_width_bits=16,first_sample=0,identical_samples=1280000,sha256_pcm=sha(pcm))
    print('audio',report['audio']['identical_samples'],flush=True)
if len(report['video'])==4 and 'audio' in report:
    (out/'verified.json').write_text(json.dumps(report,indent=2))
    print('all streams verified',flush=True)
