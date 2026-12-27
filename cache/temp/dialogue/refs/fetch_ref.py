"""Extract only the needed public manual AMI files using the official ZIP index."""
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
import struct
from zipfile import ZipFile
from zlib import decompress,crc32
import sys
import json
from xml.etree import ElementTree as ET

ROOT=Path(__file__).resolve().parent
CACHE=ROOT.parent.parent/'amicheck'
URL='https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip'
SIZE=22887865
dir_file=CACHE/'central.zip'
def read(name):
    dest=ROOT/name.split('/')[-1]
    if dest.exists():
        return dest
    with ZipFile(dir_file)as z:
        info=z.getinfo(name)
    offset=info.header_offset+SIZE-dir_file.stat().st_size
    end=offset+info.compress_size+511
    # ZIP headers for UTF8 filenames with date extras.
    result=subprocess.run(['curl.exe','-fsSL','--range',f'{offset}-{end}','--retry','2','--max-time','25',URL],stdout=subprocess.PIPE,check=True)
    raw=result.stdout
    if len(raw)==SIZE:
        raw=raw[offset:end+1]
    assert raw[:4]==b'PK\x03\x04',repr(raw[:150])
    n,x=struct.unpack_from('<HH',raw,26)
    assert raw[30:30+n].decode()==name
    start=30+n+x
    assert info.compress_type==8
    data=decompress(raw[start:start+info.compress_size],-15)
    assert len(data)==info.file_size and crc32(data)==info.CRC
    ET.fromstring(data)
    dest.write_bytes(data)
    print('Saved',dest.name,len(data),flush=True)
    return dest

if __name__=='__main__':
    if not dir_file.is_file():
        dir_file=ROOT/'central.zip'
        if not dir_file.is_file():
            subprocess.run(['curl.exe','-fsSL','--range',f'{SIZE-532003}-{SIZE-1}','--retry','2','--max-time','70','-o',str(dir_file),URL],check=True)
    meetings=ET.parse(read('corpusResources/meetings.xml'))
    agents={a.get('observation'):{b.get('nxt_agent'):dict(camera=b.get('camera'),audio=b.get('channel'))
                              for b in a if b.tag=='speaker'}for a in meetings.iterfind('meeting')}
    (ROOT/'cameras.json').write_text(json.dumps(agents,sort_keys=True,indent=1),'utf8')
    with ZipFile(dir_file) as z:
        index=set(z.namelist())
    names=[]
    for i in sys.argv[1:]:
        for j in agents[i]:
            for folder,suffix in (('words','words'),('headGesture','head'),('focus','foa')):
                name=f'{folder}/{i}.{j}.{suffix}.xml'
                if name in index:
                    names.append(name)
    with ThreadPoolExecutor(max_workers=4)as t:
        list(t.map(read,names))
