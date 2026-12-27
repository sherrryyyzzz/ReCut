from cache.temp.field.base import *
import os
from algorithms.video.audio_sync import align_audio,audio_signature
# Input edit of the original recording. The importer sees only video and sound.
grid=[(4,'Closeup4'),(8,'L'),(14.2,'Closeup3'),(18.8,'Closeup1'),(23.2,'R'),(28,'C'),(33.6,'Closeup3'),(38.8,'Closeup4'),(42.4,'L'),(47.2,'Closeup3'),(52.4,'R'),(57.6,'Closeup1'),(62.2,'Closeup3'),(66.6,'Closeup2'),(71.4,'C'),(77,'R'),(82.2,'Closeup4'),(86.2,'L'),(90.8,'Closeup3'),(94.8,'Closeup2'),(100,'')]
items=['master.mp4','across.mp4','talk.mp4','listen.mp4','left.mp4']
def main():
    inputs=[]; pieces=[]
    cams=sorted(set(c for _,c in grid[:-1]))
    for idx,k in enumerate(cams):
        inputs.extend(['-threads',1,'-i',f'IN1002.{k}_orig.avi'])
        starts=[i for i,(_,cam) in enumerate(grid) if cam==k]
        s=f'[{idx}:v]trim=end_frame=2500,setpts=N/(25*TB),crop=704:560:8:8,setsar=1'
        if len(starts)>1:s+=f',split={len(starts)}'
        pieces.append(s+''.join(f'[k{i}]' for i in starts))
        for i in starts:
            pieces.append(f'[k{i}]trim=start_frame={round(25*grid[i][0])}:end_frame={round(25*grid[i+1][0])},setpts=PTS-STARTPTS[x{i}]')
    num=len(grid)-1
    pieces.append(''.join(f'[x{i}]' for i in range(num))+f'concat=n={num}:v=1:a=0,fps=25,scale=720:540:flags=lanczos,setsar=1,eq=gamma=1.06[v]')
    ff(*inputs,'-i','IN1002.Mix-Headset.wav','-filter_complex_threads',2,'-filter_complex',';'.join(pieces),'-map','[v]','-map',f'{len(cams)}:a','-af','atrim=start=4:end=100,asetpts=PTS-STARTPTS,highpass=f=80,acompressor=threshold=0.1:ratio=3:attack=4:release=180:makeup=1.9,alimiter=limit=0.90:level=0:latency=1',*e._H264,'-crf','16','-g',50,*e._AAC,'-movflags','+faststart',items[0])
    print(e._probe(base/items[0]),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':
        main()
        single(items[1],'R',2.4,101.2)
        single(items[2],'Closeup2',.8,101.6,'Mix-Lapel')
        single(items[3],'Closeup4',3.4,101.8)
        # use the longer raw L angle rather than the first uncut diagnostic.
        single('side.mp4','L',2,101.2)
    items[-1]='side.mp4'
    for item in items[1:]:
        print(item,align_audio(audio_signature(base/items[0]),audio_signature(base/item)),flush=True)
    run(sys.argv[2],items)
