from configs import local
import imageio_ffmpeg
import subprocess, cv2
from pathlib import Path
dest=local.OUT/'four-stress'
parts=[('p4',24.,29.6,'绿背心','身体前倾时跟随人脸'),('p22',67.4,78.2,'蓝衬衫','从起身到坐下，改为局部遮挡'),('p1',53.6,58.2,'深色上衣','其他人的单人近景保留原画'),('p6',67.4,73.,'米色衬衫','缩小对后排的遮挡'),('p4',82.2,86.8,'绿背心','转向侧面后继续跟踪'),('p1',0.,4.,'深色上衣','空镜保留，入画前开启保护')]
cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-nostdin','-y','-filter_complex_threads','2']
filters=[]
def label(text,size,x,y,color='white',bold=True):
 font="msyhbd" if bold else "msyh"
 return f"drawtext=fontfile='C\\:/Windows/Fonts/{font}.ttc':text='{text}':fontcolor={color}:fontsize={size}:x={x}:y={y}"
for i,(pid,start,end,name,subtitle) in enumerate(parts):
 for group in ('before','after'):
  cmd+=['-ss',str(start),'-t',str(round(end-start,2)),'-threads','1','-i',str(dest/group/f'{pid}.mp4')]
 text=[label('优化前',26,30,21,'0xffb38a'),label('优化后',26,760,21,'0x84f2d1'),
       label(f'镜外  ReCut    /    0{i+1}   ·   06',20,'w-tw-30',24,'0xbac5d4',False),
       label(name,30,30,635,'0x84f2d1'),label(subtitle,26,196,638),
       label(f'原片   {start:.1f} – {end:.1f} 秒',22,'w-tw-30',640,'0xd2d7de',False),
       label('AMI Meeting Corpus  IN1002    /    CC BY 4.0    /    节选、编剪、打码    ·    仅供本机复核',17,30,688,'0x9ca9b8',False)]
 filters.append(f'[{2*i}:v]pad=730:540:0:0:0x101821[l{i}];[l{i}][{2*i+1}:v]hstack=inputs=2:shortest=1,pad=1450:720:0:70:0x101821,'+','.join(text)+f',setsar=1,setpts=PTS-STARTPTS[p{i}]')
filters.append(''.join(f'[p{i}]' for i in range(len(parts)))+f'concat=n={len(parts)}:v=1:a=0[v]')
out=dest/'highlights.mp4'
cmd+=['-filter_complex',';'.join(filters),'-map','[v]','-an','-r','30','-fps_mode','cfr','-threads','4','-c:v','libx264','-preset','veryfast','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart',str(out)]
p=subprocess.run(cmd,stderr=subprocess.PIPE)
if p.returncode:print(p.stderr.decode('utf8','replace')[:1300]);raise SystemExit(1)
cap=cv2.VideoCapture(str(out))
print(cap.get(7),cap.get(5),out.stat().st_size)
for sec in (2.8,10,18,24,33):
 cap.set(0,sec*1000)
 cv2.imwrite(str(Path(__file__).parent/f'clip{sec}.jpg'),cap.read()[1])

