"""Build exact review stills and a silent comparison of four or five 20 s clips.

Run from ReCut with runtime/python/python.exe scripts/grapple_highlights.py
or add --stills-only to refresh just the review frames.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile
from unicodedata import east_asian_width

from configs import local
import cv2
import imageio_ffmpeg


DEST = local.OUT / 'grapple-stress'
REQUIRED = ('ring', 'hold', 'sport', 'street')
PURPOSE = dict(ring='开发素材', hold='开发素材', sport='回归测试', street='回归测试', blind='独立验证')
FPS, FRAMES = 30, 600
SHARE_ALIKE = re.compile(r'CC\s+BY-SA\s+(\d\.\d)', re.IGNORECASE)
FFMPEG = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
if not FFMPEG.is_relative_to(local.ROOT):
    raise RuntimeError('Use the portable FFmpeg bundled with ReCut')
BASE = [str(FFMPEG), '-v', 'error', '-nostdin', '-y', '-filter_threads', '2']
TEXT, MUTED = '0xe8eef5', '0xb7c6d6'
COLORS = ('0xffb08a', '0x83f4cd')


def load_scenes():
    name, _, data = (DEST / 'stats.js').read_text('utf-8-sig').partition('=')
    if name.strip() != 'window.SCENES':
        raise ValueError('Expected window.SCENES in stats.js')
    scenes = json.loads(data.strip().removesuffix(';'))
    by_id = {s['id']: s for s in scenes}
    order = REQUIRED + (('blind',) if 'blind' in by_id else ())
    if len(scenes) != len(order) or set(by_id) != set(order):
        raise ValueError(f'Expected exactly one scene for each of {order}')
    return [by_id[key] for key in order]


def labels(root, scene, index, count):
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
    purpose = PURPOSE[scene['id']]
    add(f'镜外  ReCut     /     {index+1:02}  ·  {count:02}', 20, 24, 21, MUTED)
    add(purpose, 20, 270, 21, COLORS[1], True)
    add(scene['title'], 27, 382, 15, TEXT, True, 680)
    add(f'原片   {start:.2f} – {start+FRAMES/FPS:.2f} 秒     ·     合辑共 {count*FRAMES//FPS} 秒     ·     静音', 19,
        'w-tw-24', 22, MUTED)
    add('打码目标', 21, 24, 58, COLORS[1], True)
    add(scene['target'], 22, 132, 57, TEXT, False, 1380)
    for i, (key, caption) in enumerate((('before', '旧版'), ('after', '新版'))):
        d = scene[key]
        x = 24 + 780*i
        add(caption, 26, x, 549, COLORS[i], True)
        add(f"局部命中  {d['local']} / {d['visible']}", 22, x+86, 552, TEXT, True, 189)
        add(f"漏码  {d['miss']}", 22, x+288, 552, TEXT, True, 94)
        add(f"误遮  {d['spill']} / {d['others']}", 22, x+403, 552, TEXT, True, 164)
        add(f"整屏  {d['full']:.2f} 秒", 20, x+587, 553, TEXT, False, 132)
        add(f"分析均值  {d['median']:.2f} 秒", 24, x, 593, COLORS[i], True, 244)
        add(f"首次总耗时  {d['total']:.2f} 秒", 22, x+285, 595, TEXT, True, 245)
        add(f"首次分析  {d['scan']:.2f} 秒      规划  {d['plan']:.2f} 秒      导出  {d['export']:.2f} 秒",
            18, x, 632, MUTED, False, 720)
    add('每段抽查 50 次。目标可见脸框覆盖不足 90% 计漏码，旁人脸框覆盖至少 50% 计误遮。'
        '局部命中不含整屏保护。分析均值取两次分析的平均值。', 18, 24, 687, MUTED, False, 1490)
    cc = SHARE_ALIKE.search(scene['license'])
    share = f'本片段改编沿用 CC BY-SA {cc[1]}。' if cc else ''
    add(f"素材   {scene['author']}     /     {scene['license']}      ·      "
        f'已节选、静音、缩放、转为每秒 30 帧并打码。{share}出处及许可见同目录 index.html',
        17, 24, 723, MUTED, False, 1490)
    return ','.join(lines)


def check(path, frames):
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if (not video.isOpened() or video.get(cv2.CAP_PROP_FPS) != FPS
                or video.get(cv2.CAP_PROP_FRAME_COUNT) != frames):
            raise ValueError(f'{path} must contain {frames} frames at {FPS} fps')
    finally:
        video.release()


def stills(root, scene):
    """Use the frame number, without seeking to a neighbouring keyframe."""
    folder = DEST / scene['id']
    focus = min(FRAMES-1, max(0, int(float(scene['focus']) * FPS + .5)))
    for name in ('before', 'after', 'source'):
        source = folder / f'{name}.mp4'
        if name == 'source' and not source.is_file():
            continue
        check(source, FRAMES)
        output = root / f'{name}.png'
        subprocess.run(BASE + ['-threads', '2', '-i', str(source), '-map', '0:v:0', '-an',
                               '-vf', f'select=eq(n\\,{focus})', '-frames:v', '1',
                               '-threads', '1', '-update', '1', str(output)], cwd=root, check=True)
        output.replace(folder / output.name)


def command(root, scene, index, output, count):
    cmd = BASE + ['-filter_complex_threads', '2']
    filters = []
    for i, name in enumerate(('before.mp4', 'after.mp4')):
        source = DEST / scene['id'] / name
        cmd += ['-threads', '2', '-i', str(source)]
        filters.append(f'[{i}:v]setpts=PTS-STARTPTS,scale=768:432:flags=lanczos,setsar=1[s{i}]')
    filters.append('[s0]pad=780:432:0:0:0x101821[left];'
                   '[left][s1]hstack=inputs=2:shortest=1,pad=1548:764:0:100:0x101821,'
                   'drawbox=x=773:y=544:w=2:h=114:color=0x304150:t=fill,'
                   'drawbox=x=24:y=670:w=1500:h=2:color=0x304150:t=fill,'
                   + labels(root, scene, index, count) + '[v]')
    return cmd + ['-filter_complex', ';'.join(filters), '-map', '[v]', '-an',
                  '-r', str(FPS), '-fps_mode', 'cfr', '-threads', '3', '-c:v', 'libx264',
                  '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-crf', '18', '-bf', '0',
                  str(output)]


def verify_reel(path, frames):
    check(path, frames)
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        n = 0
        while video.grab():
            n += 1
        if n != frames:
            raise ValueError(f"{path} decoded only {n} of {frames} frames")
    finally:
        video.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stills-only', action='store_true')
    args = parser.parse_args()
    scenes = load_scenes()
    count = len(scenes)
    with tempfile.TemporaryDirectory(dir=local.CACHE / 'temp') as scratch:
        root = Path(scratch)
        parts = []
        for i, scene in enumerate(scenes):
            stills(root, scene)
            if args.stills_only:
                continue
            output = root / f'{i:02}.mp4'
            subprocess.run(command(root, scene, i, output, count), cwd=root, check=True)
            check(output, FRAMES)
            parts.append(f'file {output.name}')
        if args.stills_only:
            return
        playlist = root / 'reel.txt'
        playlist.write_text('\n'.join(parts), encoding='ascii')
        result = root / 'highlights.mp4'
        authors = ' / '.join(dict.fromkeys(s['author'] for s in scenes))
        credits = []
        for i, s in enumerate(scenes):
            credits.append(f"{i+1}. {s['title']} | {s['author']} | {s['license']} | {s['source']}")
            if cc := SHARE_ALIKE.search(s['license']):
                credits.append(f'Adaptation licensed under CC BY-SA {cc[1]} '
                               f'https://creativecommons.org/licenses/by-sa/{cc[1]}/')
        comment = 'Excerpted, muted, scaled, converted to 30 fps, masked and compared.\n' + '\n'.join(credits)
        title = f'镜外 ReCut · 自动打码跟踪与耗时对照（{count} 段，共 {count*FRAMES//FPS} 秒）'
        subprocess.run(BASE + ['-f', 'concat', '-i', str(playlist), '-map', '0:v:0', '-c', 'copy',
                               '-an', '-metadata', f'artist={authors}',
                               '-metadata', f'title={title}', '-metadata', f'comment={comment}',
                               '-movflags', '+faststart', str(result)], cwd=root, check=True)
        verify_reel(result, count * FRAMES)
        for i, scene in enumerate(scenes):
            time = i * FRAMES/FPS + float(scene['focus'])
            name = 'comparison' if not i else scene['id']
            subprocess.run(BASE + ['-ss', str(time), '-i', str(result), '-frames:v', '1',
                                   '-q:v', '2', '-update', '1', str(DEST / (name+'.jpg'))], check=True)
        result.replace(DEST / result.name)
        playlist.write_text('\n'.join("file '" + (DEST / s['id'] / 'after.mp4').as_posix()
                                      .replace("'", "'\\''") + "'" for s in scenes), encoding='utf8')
        movie = root / 'after-all.mp4'
        subprocess.run(BASE + ['-f', 'concat', '-safe', '0', '-i', str(playlist), '-map', '0:v:0',
                               '-c:v', 'copy', '-an', '-metadata', f'artist={authors}', '-metadata',
                               'title=镜外 ReCut · 优化后自动打码连播', '-metadata',
                               'comment=' + comment.replace('masked and compared', 'masked'),
                               '-movflags', '+faststart', str(movie)], cwd=root, check=True)
        verify_reel(movie, count * FRAMES)
        movie.replace(DEST / movie.name)


if __name__ == '__main__':
    main()
