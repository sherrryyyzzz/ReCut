"""Reproducible offline A/B benchmark. The old runtime lives only in the isolated workspace."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'cache/temp/scenes'
SNAPSHOT = WORK / 'baseline'
RESULT = ROOT / 'data/output/scene-stress'
SCENES = ('cook', 'sport', 'street', 'talk', 'extra')


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')


def run(args):
    if args.version == 'before':
        if not (SNAPSHOT / 'backend/projects.py').is_file():
            raise FileNotFoundError('Missing isolated before version')
        sys.path.insert(0, str(SNAPSHOT))
        import imageio_ffmpeg
        original = Path(imageio_ffmpeg.get_ffmpeg_exe())
        isolated = SNAPSHOT / original.name
        if not isolated.exists():
            shutil.copyfile(original, isolated)
        os.environ['IMAGEIO_FFMPEG_EXE'] = str(isolated)
    from configs import local
    import cv2
    cv2.setNumThreads(2)
    work = SNAPSHOT / 'runs' / args.job / args.version
    local.PROJECTS = work
    local.DATA = work
    from backend import projects
    from algorithms.detection.faces import FaceIndex
    from algorithms.detection.body_models import BodyModels
    from algorithms.detection.reid import BodyIndex
    from algorithms.detection import motion_heads, return_tracks
    from algorithms.video import engine
    assert Path(projects.__file__).resolve().parents[1] == (SNAPSHOT if args.version == 'before' else ROOT)
    case = args.scene
    folder = work / case
    (folder / 'raw').mkdir(parents=True, exist_ok=True)
    source = folder / 'raw/main.mp4'
    dest = RESULT / case
    dest.mkdir(parents=True, exist_ok=True)
    measurements = folder / 'timing.json'
    times = collections.defaultdict(float)
    counts = collections.Counter()

    def count(cls, name):
        original = getattr(cls, name)
        def measured(*a, **kw):
            start = time.perf_counter()
            result = original(*a, **kw)
            label = cls.__name__.split('.')[-1]+'.'+name
            times[label] += time.perf_counter()-start
            counts[label] += 1
            return result
        setattr(cls, name, measured)

    def progress(f, label):
        if label != progress.label and ('秒' not in label or counts['FaceIndex.add'] % 10 == 0):
            print(round(time.perf_counter()-t0, 1), label, flush=True)
            progress.label = label
    progress.label = ''
    if args.stage != 'finish':
        if measurements.exists():
            raise FileExistsError('Use a fresh job name for each benchmark')
        shutil.copyfile(WORK/case/'input.mp4', source)
        stat = dict(scene=case, version=args.version, job=args.job,
                    sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        for cls, name in [(FaceIndex, 'add'), (BodyModels, 'detect'), (BodyModels, 'embed'),
                          (BodyIndex, 'observe'), (engine, '_scan'), (engine, '_proxy'),
                          (motion_heads, 'prepare'), (return_tracks, 'prepare')]:
            count(cls, name)
        if args.version == 'after' or args.suite == 'grapple':
            from algorithms.detection import scene_heads
            count(scene_heads, 'prepare')
        if args.suite == 'grapple' and args.version == 'after':
            from algorithms.detection import contact
            count(contact, 'prepare')
        t0 = time.perf_counter()
        doc = projects.make(case, case)
        faces = FaceIndex(folder)
        bodies = BodyIndex(folder, BodyModels())
        projects.ingest(doc, [('v1','main.mp4','main','raw/main.mp4')], folder, faces, progress, bodies=bodies)
        projects.decisions(doc)
        stat.update(scan=time.perf_counter()-t0, calls=counts, profile=times,
                    people=len(doc['people']), shots=len(doc['shots']))
        write(folder/'doc.json', doc)
        write(measurements, stat)
        print(stat, flush=True)
    else:
        stat = json.loads(measurements.read_text('utf8'))
        doc = json.loads((folder/'doc.json').read_text('utf8'))
    if args.stage == 'scan':
        return
    pid = args.target
    assert pid and any(p['id'] == pid for p in doc['people'])
    doc['settings'].update(blocked=[pid], mosaic=[pid])
    t0 = time.perf_counter()
    clips = projects.clips_for(doc, 'mute')
    t1 = time.perf_counter()
    if len(clips) != len(doc['shots']):
        raise RuntimeError("Unexpected skipped shot")
    movie = folder/'output.mp4'
    engine.export_video(clips, movie, lambda *a: None, mute=True)
    t2 = time.perf_counter()
    stat.update(target=pid, plan=t1-t0, export=t2-t1, total=stat['scan']+t2-t0)
    shots, choices = projects.decisions(doc)
    plan = [dict(id=s['id'], start=s['start'], end=s['end'], action=q['action'], use=q.get('use'),
                 m=q.get('mosaic',[]), absent=q.get('mosaic_absent'), review=q.get('mosaic_review'))
            for s,q in zip(shots, choices, strict=True)]
    assert all(p['use']==p['id'] and p['action'] in ('keep','mosaic') for p in plan)
    write(folder/'plan.json', plan)
    write(measurements, stat)
    print('RESULT', case, pid, {k: round(stat[k],3) for k in ('scan','plan','export','total')}, flush=True)
    if args.publish:
        from scripts.check_screening import check
        report = check(doc, movie, 'mute')
        print('render check', report['ok'],flush=True)
        write(folder/'check.json', report)
        if not report['ok']:
            raise ValueError(str(report)[:1200])
        for suffix, name in [('.mp4','output.mp4'),('.json','plan.json'),('-check.json','check.json'),
                             ('-timing.json','timing.json')]:
            shutil.copyfile(folder/name, dest/(args.version+suffix))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version', choices=['before','after'])
    parser.add_argument('scene', choices=SCENES + ('ring', 'hold', 'blind'))
    parser.add_argument('--suite', choices=('scenes','grapple'), default='scenes')
    parser.add_argument('--job', default='run1', type=lambda name:name if name.isalnum() else parser.error('job'))
    parser.add_argument('--stage', choices=['scan','finish','all'], default='all')
    parser.add_argument('--target')
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if args.suite == 'grapple':
        WORK = ROOT / 'cache/temp/grapple'
        SNAPSHOT = WORK / 'baseline'
        RESULT = ROOT / 'data/output/grapple-stress'
    elif args.scene not in SCENES:
        parser.error("ring, hold and blind belong to --suite grapple")
    run(args)
