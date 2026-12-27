from pathlib import Path
import subprocess,sys
root=Path('.').resolve()
cmd=sys.argv[1]
for i,at in enumerate([86500000,90266667,94033333]):
 path=Path('chunk'+str(i)+'.bin')
 if not path.exists():path=path.with_suffix('.tmp')
 if not path.exists():continue
 data=path.read_bytes()
 with Path('sparse.mp4').open('r+b') as f:
  f.seek(at);f.write(data)
 print(i,len(data))
for t in [530,541,562,569]:
 subprocess.run([cmd,'-v','quiet','-ss',str(t),'-i','sparse.mp4','-threads','1','-an','-vf','scale=360:202','-frames:v','1','-y',f'p{t}.jpg'],creationflags=subprocess.CREATE_NO_WINDOW)

