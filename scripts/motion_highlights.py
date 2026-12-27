"""Create the silent before/after reel from the two verified motion screenings."""
from configs import local
import imageio_ffmpeg
import subprocess

dest = local.OUT / 'motion-stress'
parts = [
    (0, 4.0, '开场选人', '跟随右侧的米白道服示范者', 1),
    (4.2, 6.6, '举手遮挡', '手臂挡住脸后，检查落点', 2),
    (26.6, 30.6, '前景横穿', '搭档从镜头前走过，示范者留在后方', 1),
    (31.4, 36.6, '更换搭档', '两人换位，示范者快速转身', 1),
    (44.0, 46.8, '交叉摔倒', '脸部重合时，马赛克仍会碰到搭档', 2),
    (56.4, 60.4, '地面动作', '示范者俯身，搭档倒地', 1),
    (67.3, 71.9, '起身交手', '检查再次交错后的跟随方向', 1),
]


def label(text, size, x, y, color='white', bold=True):
    font = 'msyhbd' if bold else 'msyh'
    return (f"drawtext=fontfile='C\\:/Windows/Fonts/{font}.ttc':text='{text}':"
            f"fontcolor={color}:fontsize={size}:x={x}:y={y}")


def main():
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-nostdin','-y','-filter_complex_threads','2']
    for f in ('before.mp4','after.mp4'):
        cmd += ['-threads','2','-i',str(dest/f)]
    panels = []
    for i in range(2):
        panels.append(f'[{i}:v]scale=768:432:flags=lanczos,setsar=1,split={len(parts)}' +
                      ''.join(f'[s{i}_{k}]' for k in range(len(parts))))
    for j,(start,end,title,subtitle,stretch) in enumerate(parts):
        stamp = f'测试片   {start:.1f} – {end:.1f} 秒' + ('     0.5 ×' if stretch==2 else '')
        lines = [
            label('优化前',27,24,19,'0xffb08a'),
            label('优化后',27,800,19,'0x83f4cd'),
            label(f'镜外  ReCut     /     合气道实拍     {j+1}  ·  {len(parts)}',19,'w-tw-24',23,'0xc2cedc',False),
            label(title,28,24,521,'0x83f4cd'), label(subtitle,25,184,523),
            label(stamp,22,'w-tw-24',526,'0xdfe5ec',False),
            label('Guillaume Erard    /    Nippon Budokan, 2017    ·    Wikimedia Commons    /    CC BY-SA 4.0    ·    节选、静音、局部慢放和打码',17,24,579,'0xb5c3d3',False)
        ]
        for i in range(2):
            panels.append(f'[s{i}_{j}]trim=start_frame={round(start*30)}:end_frame={round(end*30)},'
                          f'setpts={stretch}*(PTS-STARTPTS),fps=30[cut{i}_{j}]')
        panels.append(f'[cut0_{j}]pad=780:432:0:0:0x101821[l{j}];'
                      f'[l{j}][cut1_{j}]hstack=inputs=2:shortest=1,pad=1548:620:0:66:0x101821,'
                      + ','.join(lines) + f'[p{j}]')
    panels.append(''.join(f'[p{i}]' for i in range(len(parts)))+f'concat=n={len(parts)}:v=1:a=0[v]')
    cmd += ['-filter_complex',';'.join(panels),'-map','[v]','-an','-r','30','-fps_mode','cfr',
            '-threads','4','-c:v','libx264','-preset','veryfast','-pix_fmt','yuv420p','-crf','18',
            '-metadata','artist=Guillaume Erard',
            '-metadata','copyright=CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/',
            '-metadata','comment=Edited from https://commons.wikimedia.org/wiki/File:Ueshiba_Mitsuteru_(Nippon_Budokan,_2017).webm',
            '-movflags','+faststart',str(dest/'highlights.mp4')]
    subprocess.run(cmd,check=True)


if __name__ == "__main__":
    main()

