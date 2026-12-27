from pathlib import Path
import subprocess, imageio_ffmpeg, json
meta=dict(duration=96, title="Open Hardware Panel", year=2022, url="https://archive.fosdem.org/2022/schedule/event/open_research_open_hardware/", license="CC BY 2.0 BE", license_url="https://creativecommons.org/licenses/by/2.0/be/deed.en", origin=180, video="https://video.fosdem.org/2022/D.research/open_research_open_hardware.mp4", speakers=dict(A="Andre Maia Chagas", B="Ihor Sobianin", C="Julian Stirling", D="Matthieu Totet"))
meta["credit"]="FOSDEM 2022 / Open Hardware Panel / Matthieu Totet, Andre Maia Chagas, Ihor Sobianin, Julian Stirling / "+meta["url"]+" / CC BY 2.0 BE "+meta["license_url"]+" / excerpt 03:00-04:36, reframed webcam views and new edit with shared conference audio"
meta["crops"]={seat: dict(x=1156, y=126+124*i, w=102, h=86) for i,seat in enumerate("ABCD")}
meta["layout"]="Right hand column from top to bottom. 102 x 86 enlarged to 570 x 480, pillarboxed to 640 x 480."
meta["source_evidence"]="directory.html, event.html, licence.html, ranges.json and original byte ranges with .hdr files. hw.mp4 contains only selected ranges."
Path("source.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
assert "complete" in Path("grab.log").read_text()
args=[imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-xerror","-nostdin","-threads","3","-ss","180","-i","hw.mp4","-t","96","-map","0:v:0","-map","0:a:0","-vf","fps=25:start_time=0","-c:v","libx264","-preset","veryfast","-threads","5","-crf","13","-g","50","-c:a","aac","-ar","48000","-b:a","160k","-metadata","comment="+meta["credit"],"-movflags","+faststart","panel96-cfr.mp4"]
subprocess.run(args, check=True,creationflags=subprocess.CREATE_NO_WINDOW)
print("complete")
