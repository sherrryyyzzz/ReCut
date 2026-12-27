"""Package ReCut's actual draft as a subtitled screening copy and A/B presentation."""
from cache.temp.livecut.stage import *
from concurrent.futures import ThreadPoolExecutor
from scripts.check_live import EXAMPLE
home=CACHE/'temp'/'realrun'
folder=PROJECTS/EXAMPLE
project=projects.get(EXAMPLE)
shots,plan=projects.decisions(project)
index={s['id']:s for s in shots}
assert len(plan)==len(grid) and all(x['use'] for x in plan)
files={'compare':'Recut-6e027e2ea10a4d3b-9a3d35ef.mp4','result':'Recut-6e027e2ea10a4d3b-f033edc4.mp4'}
subs=[
(0,4.3,'欢迎大家参加项目启动会。'),
(4.3,8.3,'接下来的二十五分钟，'),
(8.3,11.6,'我们会按这份议程展开讨论。'),
(11.6,16.7,'开始之前，大家先互相认识一下。'),
(16.7,18.6,'我担任项目经理。'),
(18.6,21.4,'你能再做个自我介绍吗？'),
(21.4,25.0,'大家好，我负责工业设计。'),
(25.0,26.0,'好的。'),
(26.0,29.8,'我负责市场工作。'),
(29.8,33.4,'我负责用户界面设计。'),
(33.4,36.4,'很好。'),
(36.4,40.3,'我们要设计一款新的遥控器。'),
(40.3,42.6,'噢，我得先登记一下出席情况。'),
(42.6,46.3,'我来核对一下到场的同事。'),
(48.7,51.2,'大家都准时到了。'),
(52.9,55.7,'回到正题，我们要设计一款新遥控器。'),
(55.7,60.6,'它要有特色、够时尚，还要容易上手。'),
(60.6,65,'这就是我们大致的设计要求。')]
notes=[
'假设浅色短发的界面设计师撤回出镜，右侧自动切到主持人。',
'市场专员正在听会，这个镜头可以保留。',
'全景里有人背对镜头，身份不确定。自动选用同期近景。',
'保留主持人发言。介绍姓名的短句已消音。',
'保留工业设计师的自我介绍，隐去姓名。',
'保留市场专员的发言，隐去姓名。',
'自动切到主持人的反应。原声预先静音，字幕保留发言大意。',
'回到现场对话，继续使用原来的镜头。',
'主持人提出设计任务，主剪画面保持不变。',
'识别到界面设计师，切换机位。同期声保持连续。',
'全景身份不确定，继续使用同期近景。点名声已预先隐去。',
'登记结束，保留主持人的现场反应。',
'再次识别到界面设计师。换用同一时间的另一机位。',
'设计要求仍用主持人的原话和原画面。',
'整场节选保留 65 秒，替换 6 个镜头，保留 9 个镜头。']
def txt(msg,x,y,size,color='F2F5F7',bold=False,span=None,box=False):
    font="C\\:/Windows/Fonts/msyh"+('bd' if bold else '')+'.ttc'
    f=f"drawtext=fontfile='{font}':text='{msg}':x={x}:y={y}:fontsize={size}:fontcolor=0x{color}:expansion=none"
    if span:f+=f":enable='gte(t,{span[0]})*lt(t,{span[1]})'"
    if box:f+=':box=1:boxcolor=black@0.72:boxborderw=5|10|5|10'
    return f
def bar(x,y,w,h,c):
    return f'drawbox=x={x}:y={y}:w={w}:h={h}:color=0x{c}:t=fill'
def graph(mode):
    if mode=='result':
        parts=[txt(s,'(w-text_w)/2',433,23,'FFFFFF',False,(a,b),True) for a,b,s in subs]
        parts.append(txt('发言已静音  /  字幕为意译',20,20,17,'FFFFFF',False,(29.8,33.4),True))
        return '[1:v]'+','.join(parts)+'[out]'
    filters=['[0:v]fps=30,tpad=stop_mode=clone:stop_duration=0.1,trim=end_frame=1950,scale=608:456:flags=lanczos,setsar=1[l]',
             '[1:v]scale=608:456:flags=lanczos,setsar=1[r]',
             '[l]pad=1280:720:24:78:color=0x101316[left]',
             '[left][r]overlay=x=648:y=78:shortest=1[canvas]']
    parts=[bar(24,26,5,27,'FCB79B'),bar(648,26,5,27,'84ECC8'),
           txt('主剪',44,23,28,'F6F8FA',True),txt('重剪',668,23,28,'F6F8FA',True),
           txt('镜外  ReCut','w-text_w-25',27,20,'ACB5BE',True),
           bar(24,657,1232,2,'343A42'),
           txt('AMI Meeting Corpus   /   ES2002a     ·     CC BY 4.0',24,676,17,'A4ACB7'),
           txt('自动选片    /    原声预处理    /    撤回出镜为演示设定','w-text_w-24',675,17,'A4ACB7')]
    for i,(start,cam,alt,topic) in enumerate(grid):
        span=(round(start-56,2),round(grid[i+1][0]-56,2) if i+1<len(grid) else 65)
        change=plan[i]['action']=='replace'
        assert change==(cam in ('C','W'))
        assert abs(index[plan[i]['id']]['start']-span[0])<.001
        right={'v1':cam,'v2':alt,'v3':'B'}[index[plan[i]['use']]['video']]
        col='8BEBC8' if change else 'BFC9CF'
        parts.extend([txt(names[cam],128,27,22,'FFB599' if change else 'BFC9CF',False,span),
                      txt(names[right],752,27,22,col,False,span),
                      txt(f'{i+1:02d}  /  15','632-text_w',27,20,'AAB3BE',False,span),
                      txt('换机位' if change else '保留原镜头',943,27,21,col,True,span),
                      txt(notes[i],'(w-text_w)/2',609,22,col,False,span)])
        if cam=='W':
            parts.append(f"drawbox=x=409:y=191:w=68:h=76:color=0xFFB18F:t=3:enable='gte(t,{span[0]})*lt(t,{span[1]})'")
    parts.extend(txt(s,'(w-text_w)/2',554,32,'FFFFFF',True,(a,b)) for a,b,s in subs)
    filters.append('[canvas]'+','.join(parts)+'[out]')
    return ';'.join(filters)
def show(mode):
    example='test' in sys.argv
    label=home/(mode+'.ffscript')
    label.write_text(graph(mode),encoding='utf8')
    source=home/'draft.mp4'
    dest=home/(mode+'-test.jpg') if example else OUT/files[mode]
    command=['-threads','2','-i',folder/'raw/main.mp4','-threads','2','-i',source,
             '-filter_complex_threads','2','-/filter_complex',label,'-map','[out]']
    if example:command+=['-ss','3.86','-an','-frames:v','1','-q:v','2']
    else:command+=['-map','1:a','-c:v','libx264','-threads:v','3','-preset','veryfast','-crf','16',
                    '-pix_fmt','yuv420p','-g','60','-c:a','copy','-movflags','+faststart',
                    '-metadata','title=镜外 ReCut · 设计组会 · '+('对比演示' if mode=='compare' else '重剪试映'),
                    '-metadata','artist=AMI Meeting Corpus | ES2002a | CC BY 4.0',
                    '-metadata','comment=ReCut edited, audio redacted, Chinese paraphrase. Simulated withdrawal. https://groups.inf.ed.ac.uk/ami/corpus/ | https://creativecommons.org/licenses/by/4.0/']
    run([*command,dest])
    print(dest)
if __name__=='__main__':
    selected=[key for key in files if key in sys.argv] or list(files)
    with ThreadPoolExecutor(2) as pool:list(pool.map(show,selected))
