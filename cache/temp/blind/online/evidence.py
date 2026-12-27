from pathlib import Path
from hashlib import sha256
import json, re
seek,end=map(int,Path("grab.log").read_text().splitlines()[0].split())
tags=["0-320000"]+[f"{a}-{min(a+1750000,end)-1}" for a in range(seek,end,1750000)]+["-1550000"]
items=[]
with Path("hw.mp4").open("rb") as sparse:
 for tag in tags:
  name="hw."+tag
  headers=Path(name+".hdr").read_text()
  a,b,total=map(int,re.search(r"content-range: bytes (\d+)-(\d+)/(\d+)",headers.lower()).groups())
  data=Path(name+".data").read_bytes()
  sparse.seek(a)
  assert total==96892585 and sparse.read(len(data))==data and len(data)==b-a+1
  items.append(dict(file=name+".data",url=Path(name+".url").read_text(),start=a,end=b,sha256=sha256(data).hexdigest(),header=name+".hdr"))
record=dict(url=json.loads(Path("source.json").read_text())["video"],original_bytes=96892585,excerpt_origin_s=180,excerpt_end_s=276,stored_as="hw.mp4 is incomplete outside the listed source ranges. panel96-cfr.mp4 is a continuous decoded excerpt with 25 fps and 48 kHz shared conference audio.",ranges=items)
Path("ranges.json").write_text(json.dumps(record,indent=2))
print("verified", len(items), "ranges")
