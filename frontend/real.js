'use strict';
const version=new URLSearchParams(location.search).get('version');
const original=version==='first';
const mosaic=version==='mosaic';
const CONFIG = {
  project: '/?project=d09c0db1b88e4293',
  compare: '/api/output/Recut-d09c0db1b88e4293-ca95e1b3.mp4',
  result: '/api/output/Recut-d09c0db1b88e4293-da14eff7.mp4',
  duration: 65,
  chapters: [
    {time: 0, title: '从人物近景切到主持人'},
    {time: 13, title: '全景里还有他的背影'},
    {time: 29, title: '自我介绍怎样保留内容'},
    {time: 41, title: '连续两个镜头换机位'}
  ]
};
if(!original){
  CONFIG.project='/?project=6e027e2ea10a4d3b';
  CONFIG.compare='/api/output/Recut-6e027e2ea10a4d3b-9a3d35ef.mp4';
  CONFIG.result='/api/output/Recut-6e027e2ea10a4d3b-f033edc4.mp4';
  CONFIG.chapters[1].title='看不清身份时自动避开';
  CONFIG.chapters[3].title='连续换机位，听声音衔接';
  document.querySelector('.info').firstChild.nodeValue='自动重剪实测';
  document.querySelector('.intro p').innerHTML='假设<strong>浅色短发的界面设计师</strong>退出画面。自动替换 4 段近景，另避开 2 段身份不确定的全景。姓名和自述原声已预先静音。';
}
document.getElementById('otherEdit').href=original?'/real.html':'/real.html?version=first';
document.getElementById('otherEdit').textContent=original?'查看自动重剪版':'对照上一版';
document.querySelector('#compare').poster=original?'/media/d09c0db1b88e4293/thumbs/meeting.jpg':'/media/6e027e2ea10a4d3b/thumbs/meeting.jpg';

if(version==='field'||mosaic){
  Object.assign(CONFIG,{
    project:'/?project=a5df1be33a90497c',
    compare:'/api/output/Recut-a5df1be33a90497c-72bc1b03.mp4',
    result:'/api/output/Recut-a5df1be33a90497c-bd60906f.mp4',
    duration:96,
    chapters:[
      {time:4,title:'前景有人经过，目标正在落座'},
      {time:24,title:'四人同框，双手挡住面孔'},
      {time:58,title:'手遮住嘴，切到发言人'},
      {time:67,title:'换机位后，起身动作继续'},
      {time:82,title:'从侧脸切回托腮近景'}
    ]
  });
  document.title='研究组开会 · 镜外 ReCut';
  document.querySelector('.info').firstChild.nodeValue='四人实拍 · 自动重剪';
  document.querySelector('.intro h1').textContent='研究组开会';
  document.querySelector('.intro p').innerHTML='只选择一次<strong>米色衬衫成员</strong>。20 个镜头中自动换掉 10 个，保留整段现场声音。橙框是观看提示，含待辨画面的保守避让。';
  document.querySelector('#compare').poster='/media/a5df1be33a90497c/thumbs/field.jpg';
  document.querySelector('#otherEdit').href='/real.html';
  document.querySelector('#otherEdit').textContent='看设计组会';
  const credit=document.querySelector('footer a');
  credit.textContent='AMI Meeting Corpus · IN1002';
  credit.href='https://groups.inf.ed.ac.uk/ami/corpus/nonscenariomeetings.shtml';
  document.querySelector('footer p').textContent='四名研究人员的实际讨论。视频经节选和重剪，退出画面为演示设定。';
}
const byId = id => document.getElementById(id);
if(mosaic){
  Object.assign(CONFIG,{
    project:'/?project=2973817be04144b3&mask=p6',
    compare:'/api/output/Recut-2973817be04144b3-00d02b1f.mp4',
    kitten:'/api/output/Recut-2973817be04144b3-7e186550.mp4',
    source:'/media/2973817be04144b3/proxy/next_v1.mp4',
    chapters:[
      {time:4,title:'从站立到落座'},
      {time:10.2,title:'近景中跟随面部移动'},
      {time:24,title:'多人同框，低头戴耳麦'},
      {time:58.2,title:'手托下巴，部分遮脸'},
      {time:82.2,title:'从双人镜头切回近景'}
    ]
  });
  document.title='自动打码 · 镜外 ReCut';
  byId('editor').firstChild.nodeValue='试选马赛克';
  document.querySelector('.info').firstChild.nodeValue='四人实拍 · 自动打码';
  document.querySelector('.intro h1').textContent='保留讲话镜头';
  document.querySelector('.intro p').innerHTML='为<strong>米色衬衫成员</strong>打码，保留全部 20 个原镜头和现场原声。切换版本可对照同一时刻。10 段打码中有 8 段位置为估计值，需复核。';
  byId('compare').removeAttribute('poster');
  byId('compare').setAttribute('aria-label','自动打码版');
  byId('result').setAttribute('aria-label','自动换镜版');
  const source=byId('result').cloneNode(false);
  source.id='source';
  source.setAttribute('aria-label','未打码的原片预览');
  byId('result').after(source);
  const controls=document.querySelector('.toggle');
  controls.classList.add('four');
  controls.children[0].textContent='马赛克';
  controls.children[1].textContent='自动换镜';
  const button=controls.children[1].cloneNode(false);
  button.setAttribute('aria-controls','source');
  button.textContent='原片';
  controls.append(button);
  const sticker=source.cloneNode(false);
  sticker.id='kitten';
  sticker.preload='metadata';
  sticker.setAttribute('aria-label','小橘猫贴图打码版');
  source.after(sticker);
  const styleButton=button.cloneNode(false);
  styleButton.setAttribute('aria-controls','kitten');
  styleButton.textContent='小橘猫';
  styleButton.title='第 3 镜头按原范围遮挡，其他打码镜头放大至 110%';
  controls.children[0].after(styleButton);
  document.querySelector('footer p').textContent='演示仅处理画面。原片可见人脸，各版本均保留现场声音，请勿作为匿名成片发布。';
}else if(version==='field'){
  byId('otherFilm').href='/real.html?version=mosaic';
  byId('otherFilm').textContent='看自动打码版';
}
byId('otherFilm').hidden=false;
const timecode = seconds => [Math.floor(seconds / 60), Math.floor(seconds % 60)]
  .map(n => String(n).padStart(2,'0')).join(':');
const modes = [...document.querySelectorAll('.toggle button')];
const films = modes.map(button => byId(button.getAttribute('aria-controls')));
let current = films[0];
const pending = new Map();
if(mosaic) pending.set(current,11.5);

byId('editor').href = CONFIG.project;
byId('runtime').textContent = timecode(CONFIG.duration);

function jump(video, seconds) {
  if (video.readyState < 1) {
    pending.set(video, seconds);
    return;
  }
  pending.delete(video);
  video.currentTime = Math.min(seconds, video.duration);
}

function play(video) {
  video.play().catch(error => {
    if (video !== current || error.name === 'AbortError') return;
    showError(video.error ? '视频暂时无法播放，请检查本机成片。' : '请点击播放器内的播放按钮。');
  });
}

function showError(message = '') {
  byId('error').textContent = message;
  byId('error').hidden = !message;
}

const jumps = CONFIG.chapters.map(({time, title}) => {
  const button = document.createElement('button');
  button.className = 'jump';
  button.innerHTML = '<time></time><span></span><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m6 4 13 8-13 8z"/></svg>';
  button.querySelector('time').textContent = timecode(time);
  button.querySelector('span').textContent = title;
  button.addEventListener('click', () => {
    jump(current, time);
    play(current);
  });
  byId('chapters').append(button);
  return button;
});

function updateTime() {
  const t = pending.get(current) ?? current.currentTime;
  const duration = Number.isFinite(current.duration) ? current.duration : CONFIG.duration;
  byId('runtime').textContent = timecode(Math.round(duration));
  jumps.forEach((button, i) => {
    const next = CONFIG.chapters[i + 1]?.time ?? Infinity;
    if (CONFIG.chapters[i].time <= t && t < next) button.setAttribute('aria-current','time');
    else button.removeAttribute('aria-current');
  });
}

films.forEach((video, i) => {
  video.addEventListener('loadedmetadata', () => {
    if (pending.has(video)) jump(video, pending.get(video));
    if (current === video) updateTime();
  });
  video.addEventListener('timeupdate', () => {
    if (current === video) updateTime();
  });
  video.addEventListener('playing', () => {
    if (current !== video) video.pause();
    else showError();
  });
  video.addEventListener('error', () => {
    if (current === video) showError('视频暂时无法播放，请检查本机成片。');
  });
  video.src = CONFIG[video.id];
  modes[i].addEventListener('click', () => {
    if (current === video) return;
    const previous = current;
    const resume = !previous.paused && !previous.ended;
    const t = pending.get(previous) ?? previous.currentTime;
    previous.pause();
    previous.hidden = true;
    current = video;
    video.hidden = false;
    video.volume = previous.volume;
    video.muted = previous.muted;
    video.playbackRate = previous.playbackRate;
    modes.forEach((button, index) => button.setAttribute('aria-pressed', String(i === index)));
    showError(video.error ? '视频暂时无法播放，请检查本机成片。' : '');
    jump(video, t);
    updateTime();
    if (resume) play(video);
  });
});
