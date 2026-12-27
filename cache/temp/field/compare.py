"""Build presentation-only overlays from the saved plan, without changing the cut."""
from cache.temp.field.base import ff,base
from scripts.check_field import EXAMPLE,SCREEN
from configs.local import PROJECTS,OUT
from backend import projects
from pathlib import Path
from algorithms.video import engine
import sys
doc=projects.get(EXAMPLE)
folder=PROJECTS/EXAMPLE
shots,plan=projects.decisions(doc)
by={s['id']:s for s in shots}
dest=OUT/f"Recut-{EXAMPLE}-72bc1b03.mp4"
# Captions and manually positioned pointers explain the footage, not detector output.
notes=[
'四人陆续入场。假设米色衬衫成员只希望从画面中退出，保留现场声音。',
'右侧的米色衬衫成员正在落座，前景还有人经过。',
'米色衬衫成员的第一段近景。只选择这一个人，后面由程序自动处理。',
'另一位成员也在戴麦克风，这段近景保留。',
'对面的两位成员正在整理设备。',
'四人同框，米色衬衫成员在画面右下角，双手挡住了脸。',
'回到个人机位，他低下头调整耳麦，面孔只露出一部分。',
'跟随现场声音，继续看同一位成员的反应。',
'书架前两人同框，右侧成员一直低头，难以看清面孔。',
'他从低头到抬头，切换画面时保留同一条主片录音。',
'蓝衬衫成员开始发言。右侧接回主片的同一段动作。',
'回到听众的反应。',
'手遮住半张脸，改用同一时刻的发言人近景。',
'回到主片后，发言人的手势和语音继续。',
'有人起身调整设备。保留起身动作，同时避开右下角的米色衬衫成员。',
'继续看蓝衬衫成员坐下，保留现场声音。',
'几位成员一起看向投影。',
'原片再次回到书架旁，这次目标转向侧面。',
'目标用手托着下巴。继续使用同一时刻的听众画面。',
'保留最后一段发言。整段 96 秒，没有跳过时间。']
assert len(plan)==len(notes) and all(c['use'] for c in plan)
def text(msg,x,y,size,col='E8ECEF',bold=False,span=None):
    font='C\\:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc'
    expr=f"drawtext=fontfile='{font}':text='{msg}':x={x}:y={y}:fontsize={size}:fontcolor=0x{col}:expansion=none"
    if span: expr+=f":enable='gte(t,{span[0]})*lt(t,{span[1]})'"
    return expr
def bar(x,y,w,h,c):
    return f'drawbox=x={x}:y={y}:w={w}:h={h}:color=0x{c}:t=fill'
def stamp(t):
    return f'{int(t//60):02d} 分 {int(t%60):02d} 秒'
def build():
    graph=['[0:v]fps=30,trim=end_frame=2880,setsar=1,pad=1536:864:36:98:color=0x101317[left]',
           '[1:v]setsar=1[right]','[left][right]overlay=780:98:shortest=1[out0]']
    mint,muted,warm='84EAC7','A9B3BD','FFB391'
    f=[bar(36,35,5,31,warm),bar(780,35,5,31,mint),
       text('主剪画面',56,29,32,'F5F6F7',True),text('自动重剪',800,29,32,'F5F6F7',True),
       text('镜外  ReCut','w-text_w-36',36,23,'C9D3DC',True),
       bar(36,783,1464,1,'3D464E'),
       text('AMI Meeting Corpus   /   IN1002    ·    CC BY 4.0    ·    节选与重剪',36,810,19,muted),
       text('仅退出画面    /    主片原声保留    /    撤回出镜为演示设定','w-text_w-36',810,19,muted)]
    for i,row in enumerate(plan):
        s=by[row['id']]
        a,b=s['start'],s['end']
        when=(a,b)
        changed=row['action']!='keep'
        cue={'portrait':'人脸再次比对','return':'同一机位待辨'}.get(s.get('guard_reason'),'多人远景待辨' if s.get('guard') else '轨迹命中' if changed else '正常画面')
        col=warm if changed else muted
        nextview={'v1':'保留主片','v2':'同期双人镜头','v3':'同期发言人','v4':'同期听众反应'}[by[row['use']]['video']]
        f+=[text(cue,227,37,23,col,False,when),text(nextview,970,37,23,mint if changed else muted,False,when),
            text(f'{i+1:02d}  /  20','756-text_w',38,22,muted,False,when),
            text(notes[i],'(w-text_w)/2',680,27,'F1F4F6',False,when)]
        # The upper right quarter of a two-shot and lower right of a group.
        if i in (1,5,8,14,17):
            x,y,w,h=(613,349,139,280) if i in (5,14) else (454,108 if i==1 else 285,294,507 if i==1 else 296)
            f.append(f"drawbox=x={x}:y={y}:w={w}:h={h}:color=0x{warm}@0.88:t=3:enable='gte(t,{a})*lt(t,{b})'")
        x=36+round(1464*a/96)
        width=round(1464*b/96)-round(1464*a/96)-3
        f+=[bar(x,746,width,6,'384149'),bar(x,746,width,6,mint if changed else 'A5B0BE')+f":enable='gte(t,{a})'"]
    graph.append('[out0]'+','.join(f)+'[out]')
    label=base/'compare.ffscript'
    label.write_text(';'.join(graph),encoding='utf8')
    args=['-threads',2,'-i',folder/'raw/master.mp4','-threads',2,'-i',SCREEN,'-filter_complex_threads',2,
          '-/filter_complex',label,'-map','[out]']
    if 'still' in sys.argv:
        ff(*args,'-ss','26','-an','-frames:v',1,'-q:v',2,base/'sample.jpg')
        return
    ff(*args,'-map','1:a',*engine._H264,'-crf',17,'-g',60,'-c:a','copy','-movflags','+faststart',
       '-metadata','artist=AMI Meeting Corpus | IN1002 | CC BY 4.0',
       '-metadata','comment=ReCut. 4–100 s, multicamera edit and captions, simulated withdrawal. https://groups.inf.ed.ac.uk/ami/corpus/ | https://creativecommons.org/licenses/by/4.0/',dest)
    print(dest,engine._probe(dest))
    ff('-ss',12.4,'-i',dest,'-frames:v',1,'-q:v',2,folder/'thumbs/field.jpg')
build()
