"""Build the silent side-by-side reel for the same-uniform return test."""
import subprocess
import tempfile
from pathlib import Path

from configs import local
import cv2
import imageio_ffmpeg


DEST = local.OUT / 'return-stress'
FPS = 30
AUTHOR = 'IAF - International Aikido Federation'
SOURCE = ('https://commons.wikimedia.org/wiki/File:'
          'Indonesia_and_Malaysia_Aikido_Demonstration_(Block_3.3)_at_WCG_2013.webm')

# Coordinates are in the two 1280 x 720 screenings, before the display resize.
REENTRY = (340, 180, 288, 162)
BACK_ROW = (100, 142, 576, 324)

# First frame (inclusive), stop frame (exclusive), title, observation, crop, stretch.
PARTS = [
    (18, 108, '开场认人', '留短须、走在最前方的参赛者是目标', None, 1),
    (285, 327, '叠化重现', '目标短暂出现在左侧，随后走出画面', None, 2),
    (948, 1032, '跪坐近景', '目标在右侧，留意两人俯身时的打码位置', None, 1),
    (1303, 1413, '换组离场', '从 43.43 至 83.83 秒，目标不在画面中', None, 1),
    (2424, 2515, '同款道服', '场上仍是另外两人，检查是否误遮', None, 1),
    (2515, 2605, '远景重返', '目标跪坐在后排，留意前后两组的位置', None, 1),
    (2515, 2605, '局部回放', '放大后排。目标的脸很小，位置估计需复核', REENTRY, 1),
    (2664, 2748, '前景遮挡', '背向镜头的参赛者经过，目标在他身后', None, 1),
    (2748, 2851, '误跟检查', '目标从后排向前走，观察马赛克跟着谁', None, 1),
    (2748, 2851, '局部回放', '放大后排。目标在右，左边是另一位参赛者', BACK_ROW, 2),
    (2851, 2964, '近景交手', '切回近景，目标从左侧开始动作', None, 1),
    (3096, 3204, '交叉分开', '两人换位，检查目标移到右侧后的打码位置', None, 1),
    (3348, 3402, '残留误遮', '112.50 秒两张脸靠近，仍遮到了搭档', (224, 96, 640, 360), 2),
    (3444, 3480, '片尾切镜', '最后 7 帧无法确认，保留整屏保护', None, 2),
]


def label(text, size, x, y, color='white', bold=True):
    font = 'msyhbd' if bold else 'msyh'
    return (f"drawtext=fontfile='C\\:/Windows/Fonts/{font}.ttc':text='{text}':"
            f"fontcolor={color}:fontsize={size}:x={x}:y={y}")


def command(index, target):
    j = index
    start, stop, title, note, crop, stretch = PARTS[index]
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-nostdin', '-y',
           '-filter_complex_threads', '2']
    panels = []
    for i, name in enumerate(('before.mp4', 'after.mp4')):
        cmd += ['-threads', '2', '-ss', f'{start/FPS:.6f}', '-i', str(DEST / name)]

    stamp = f'测试片   {start / FPS:.2f} – {stop / FPS:.2f} 秒'
    if stretch == 2:
        stamp += '     0.5 ×'
    lines = [
        label('优化前', 27, 24, 19, '0xffb08a'),
        label('优化后', 27, 800, 19, '0x83f4cd'),
        label(f'镜外  ReCut     /     同服装 · 离场与重返     {j+1}  /  {len(PARTS)}',
              19, 'w-tw-24', 23, '0xc2cedc', False),
        label(title, 28, 24, 521, '0x83f4cd'),
        label(note, 25, 184, 523),
        label(stamp, 22, 'w-tw-24', 526, '0xdfe5ec', False),
        label(f'{AUTHOR}    /    WCG 2013    ·    Wikimedia Commons    /    CC BY 3.0'
              '    ·    节选、静音、缩放、打码、慢放和对比', 17, 24, 579, '0xb5c3d3', False),
    ]
    filters = [f'trim=end_frame={stop-start}', 'setpts=PTS-STARTPTS']
    if crop:
        x, y, width, height = crop
        filters.append(f'crop={width}:{height}:{x}:{y}')
    filters += ['scale=768:432:flags=lanczos', 'setsar=1']
    if stretch == 2:
        # No zoom. Emit every source frame twice, including the last one.
        filters.append(f'zoompan=z=1:d=2:s=768x432:fps={FPS}')
    for i in range(2):
        panels.append(f'[{i}:v]' + ','.join(filters) + f'[cut{i}_{j}]')
    panels.append(f'[cut0_{j}]pad=780:432:0:0:0x101821[l{j}];'
                  f'[l{j}][cut1_{j}]hstack=inputs=2:shortest=1,'
                  'pad=1548:620:0:66:0x101821,' + ','.join(lines) + '[v]')
    cmd += ['-filter_complex', ';'.join(panels), '-map', '[v]', '-an', '-r', str(FPS),
            '-fps_mode', 'cfr', '-threads', '4', '-c:v', 'libx264', '-preset', 'veryfast',
            '-pix_fmt', 'yuv420p', '-crf', '18', '-bf', '0', str(target)]
    return cmd


def check(path, expected):
    video = cv2.VideoCapture(str(path))
    try:
        if video.get(cv2.CAP_PROP_FPS) != FPS or video.get(cv2.CAP_PROP_FRAME_COUNT) != expected:
            raise ValueError(f"{path.name} does not contain the expected {expected} frames")
    finally:
        video.release()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir=local.CACHE / "temp") as scratch:
        root = Path(scratch)
        listing, count = [], 0
        for j, (a, b, _, _, _, rate) in enumerate(PARTS):
            dest = root / f'{j:02}.mp4'
            subprocess.run(command(j, dest), check=True)
            check(dest, (b-a)*rate)
            count += (b-a)*rate
            listing.append(f'file {dest.name}')
        index = root / 'reel.txt'
        index.write_text('\n'.join(listing), encoding='ascii')
        result = root / 'highlights.mp4'
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-nostdin',
                        '-f', 'concat', '-i', str(index), '-c', 'copy', '-an',
                        '-metadata', f'artist={AUTHOR}',
                        '-metadata', 'copyright=CC BY 3.0 https://creativecommons.org/licenses/by/3.0/',
                        '-metadata', f'comment=Excerpted, muted, scaled, masked and compared. Source {SOURCE}',
                        '-movflags', '+faststart', str(result)], check=True)
        check(result, count)
        result.replace(DEST / result.name)
