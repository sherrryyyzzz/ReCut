"""Render five 20 s silent comparisons, with the independent clip last."""
import json
from pathlib import Path
import subprocess
import tempfile
from unicodedata import east_asian_width

from configs import local
import cv2
import imageio_ffmpeg


DEST = local.OUT / 'scene-stress'
ORDER = ('cook', 'street', 'talk', 'sport', 'extra')
FPS, FRAMES, COUNT = 30, 600, len(ORDER)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
BASE = [FFMPEG, '-v', 'error', '-nostdin', '-y']
TEXT, MUTED = '0xe8eef5', '0xb7c6d6'
COLORS = ('0xffb08a', '0x83f4cd')


def load_scenes():
    name, _, data = (DEST / 'stats.js').read_text('utf-8-sig').partition('=')
    if name.strip() != 'window.SCENES':
        raise ValueError('Expected window.SCENES in stats.js')
    scenes = json.loads(data.strip().removesuffix(';'))
    by_id = {s['id']: s for s in scenes}
    if len(scenes) != COUNT or set(by_id) != set(ORDER):
        raise ValueError(f'Expected exactly one scene for each of {ORDER}')
    return [by_id[key] for key in ORDER]


def labels(root, scene, index):
    # Separate UTF-8 text files avoid quoting user-visible names inside filter syntax.
    lines = []

    def add(text, size, x, y, color=TEXT, bold=False, width=None):
        text = ' '.join(str(text).split())
        if width:
            units = sum(1 if east_asian_width(c) in 'WF' else .65 for c in text)
            size = min(size, int(width / max(1, units)))
        filename = f'line{len(lines):02}.txt'
        (root / filename).write_text(text, encoding='utf8')
        font = 'msyhbd' if bold else 'msyh'
        lines.append(f"drawtext=fontfile='C\\:/Windows/Fonts/{font}.ttc':textfile={filename}:"
                     f"expansion=none:fontcolor={color}:fontsize={size}:x={x}:y={y}")

    start = float(scene['from'])
    purpose = '独立验证' if scene['id'] == 'extra' else '开发素材'
    add(f'镜外  ReCut     /     {index+1:02}  ·  {COUNT:02}', 20, 24, 21, MUTED)
    add(purpose, 20, 270, 21, COLORS[1], True)
    add(scene['title'], 27, 382, 15, TEXT, True, 700)
    add(f'原片   {start:.2f} – {start+FRAMES/FPS:.2f} 秒     ·     静音', 19,
        'w-tw-24', 22, MUTED)
    add('打码目标', 21, 24, 58, COLORS[1], True)
    add(scene['target'], 22, 132, 57, TEXT, False, 1380)
    for i, (key, caption) in enumerate((('before', '优化前'), ('after', '优化后'))):
        d = scene[key]
        x = 24 + 780*i
        add(caption, 26, x, 551, COLORS[i], True)
        add(f"漏码   {d['miss']} / {d['visible']}", 22, x+114, 555, TEXT, True)
        add(f"误遮   {d['spill']} / {d['others']}", 22, x+274, 555, TEXT, True)
        add(f"局部命中  {d['local']} 次", 20, x+456, 557)
        add(f"整屏  {d['full']:.2f} 秒", 20, x+600, 557)
        add(f"扫描  {d['scan']:.2f} 秒      规划  {d['plan']:.2f} 秒      导出  {d['export']:.2f} 秒",
            19, x, 603, MUTED, False, 506)
        add(f"总耗时  {d['total']:.2f} 秒", 20, x+535, 602, COLORS[i], True, 188)
    add('每段抽查 50 个时刻。可见目标脸框覆盖不足 90% 计漏码，旁人脸框覆盖至少 50% 计误遮。'
        '局部命中不含整屏保护。', 18, 24, 657, MUTED, False, 1490)
    add(f"素材   {scene['author']}     /     {scene['license']}      ·      "
        '已节选、静音、缩放和打码，完整来源及许可见同目录 index.html',
        17, 24, 695, MUTED, False, 1490)
    return ','.join(lines)


def check(path, frames):
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if (not video.isOpened() or video.get(cv2.CAP_PROP_FPS) != FPS
                or video.get(cv2.CAP_PROP_FRAME_COUNT) != frames):
            raise ValueError(f'{path} must contain {frames} frames at {FPS} fps')
    finally:
        video.release()


def command(root, scene, index, output):
    cmd = BASE + ['-filter_complex_threads', '2']
    filters = []
    for i, name in enumerate(('before.mp4', 'after.mp4')):
        source = DEST / scene['id'] / name
        check(source, FRAMES)
        # Pin the exact decoded frame in the review page. A browser seek
        # may present a nearby frame when pausing near a fast transition.
        focus = round(scene['focus'] * FPS)
        subprocess.run(BASE + ['-threads', '2', '-i', str(source),
                               '-vf', f'select=eq(n\\,{focus})', '-frames:v', '1',
                               str(source.with_suffix('.png'))], check=True)
        cmd += ['-threads', '2', '-i', str(source)]
        filters.append(f'[{i}:v]setpts=PTS-STARTPTS,scale=768:432:flags=lanczos,setsar=1[s{i}]')
    filters.append('[s0]pad=780:432:0:0:0x101821[left];'
                   '[left][s1]hstack=inputs=2:shortest=1,pad=1548:736:0:100:0x101821,'
                   'drawbox=x=773:y=544:w=2:h=88:color=0x304150:t=fill,'
                   'drawbox=x=24:y=641:w=1500:h=2:color=0x304150:t=fill,'
                   + labels(root, scene, index) + '[v]')
    return cmd + ['-filter_complex', ';'.join(filters), '-map', '[v]', '-an',
                  '-r', str(FPS), '-fps_mode', 'cfr', '-threads', '3', '-c:v', 'libx264',
                  '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-crf', '18', '-bf', '0',
                  str(output)]


def main():
    scenes = load_scenes()
    with tempfile.TemporaryDirectory(dir=local.CACHE / 'temp') as scratch:
        root = Path(scratch)
        parts = []
        for i, scene in enumerate(scenes):
            output = root / f'{i:02}.mp4'
            subprocess.run(command(root, scene, i, output), cwd=root, check=True)
            check(output, FRAMES)
            parts.append(f'file {output.name}')
        playlist = root / 'reel.txt'
        playlist.write_text('\n'.join(parts), encoding='ascii')
        result = root / 'highlights.mp4'
        authors = ' / '.join(dict.fromkeys(s['author'] for s in scenes))
        credits = '\n'.join(f"{i+1}. {s['title']} | {s['author']} | {s['license']} | {s['source']}"
                            for i, s in enumerate(scenes))
        subprocess.run(BASE + ['-f', 'concat', '-i', str(playlist), '-map', '0:v:0', '-c', 'copy',
                               '-an', '-metadata', f'artist={authors}',
                               '-metadata', 'title=镜外 ReCut · 五组实拍自动打码对照（100 秒）',
                               '-metadata', f'comment=Excerpted, muted, scaled, masked and compared.\n{credits}',
                               '-movflags', '+faststart', str(result)], check=True)
        check(result, COUNT * FRAMES)
        result.replace(DEST / result.name)


if __name__ == '__main__':
    main()
