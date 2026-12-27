"""Join blind visual source review to the frozen ES2003a labels.
Run from ReCut. Read only the independent reference and actual source AVIs.
Do not export a report twice or replace the official input.
"""
from pathlib import Path
import json, hashlib, datetime
import cv2
root = Path(__file__).resolve().parent
ref = root / 'es.json'
source = root.parent / 'ami' / 'ES2003a'
d = json.loads(ref.read_text(encoding='utf-8'))
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
assert digest(ref) == '7dbc58fb4b19211aefe6a5c6ec18c8d083eb418792ea0132916848e6d4963252'
assert d['camera']==dict(A='Closeup1',B='Closeup4',C='Closeup2',D='Closeup3')
assert d['duration']==80 and d['fps']==25
def sortkey(r): return r['start'],r['agent'],r['end']
def valid(agent,a,b):
    assert agent in d['camera'] and 0<=a<b<=80
    for x in (a,b):assert abs(x*25-round(x*25)) < .00001
def overlap(s,t,u,v):return max(0.,min(t,v)-max(s,u))
def intersects(p,q):
    return p['agent']==q['agent'] and overlap(p['start'],p['end'],q['start'],q['end'])>0
def table(inputs):
    rows=[]
    for agent,a,b,reason in inputs:
        valid(agent,a,b)
        words=sum(overlap(a,b,x,y) for x,y in d['spoken'][agent])
        solo=sum(overlap(a,b,o['start'],o['end']) for o in d['exclusive'] if o['agent']==agent)
        rows.append(dict(agent=agent,start=a,end=b,reason=reason,
                         spoken_s=round(words,3),solo_s=round(solo,3)))
    return sorted(rows,key=sortkey)

# Manual timing, on original 25 Hz cameras only. End times are exclusive.
occlusion_input = [
    ('A',44.56,44.68,'Hand passes directly over lips while reaching up to brush back hair.'),
    ('C',0,18.36,'Foreground monitor blocks the mouth until C straightens up.'),
    ('C',26.60,43.48,'Monitor blocks the mouth again after C settles lower in the chair.'),
    ('D',24.96,25.16,'Fingers briefly cross the lips while D moves a hand to the headset.'),
    ('D',29.24,31.88,'Monitor edge crosses the lips as D dips below the prior position.'),
]
b_down='Chin down and nose over upper lip. Lip opening not reliably visible in the dark beard at source resolution.'
profile_input=[
    ('B',13.84,14.28,'Face against left frame edge. A portion of the lips falls outside the frame.'),
    ('B',17.20,20.04,b_down), ('B',21.12,24.76,b_down),
    ('B',27.44,32.84,b_down), ('B',35.08,38.16,b_down),
    ('B',40.68,47.60,b_down), ('B',50.72,53.76,b_down),
    ('B',54.92,58.64,b_down),
    
]
supplement_input=[
    ('A',20.44,21.56,'turn','Briefly turns up toward the center, then back down.'),
    ('A',34.20,34.80,'turn','Turns from up at image left to front during a floor handover.'),
    ('A',40.16,40.96,'turn','Turns from looking down at image left to face forward.'),
    ('A',74.20,74.76,'look_up','Lifts chin and eyes to image left during B’s long turn.'),
    ('C',37.16,38.44,'look_up','Raises head and eyes from behind the monitor, looks up briefly, then levels.'),
    ('C',39.32,40.60,'turn','Turns slightly to image left and back during a change of speaker.'),
    ('C',61.56,63.44,'turn','Turns sharply up to image right, then settles down and forward.'),
    ('C',66.40,71.80,'turn','Sustained orientation to upper right with one brief dip and return, counted once.'),
    ('C',74.48,76.48,'turn','Turns up to the right, then faces forward.'),
    ('D',5.60,6.56,'turn','Quick glance and head rotation up to image right, then back.'),
    ('D',40.88,42.24,'turn','After a response, shifts up toward image right, then back down.'),
]
notes=[
    'A rests a hand under the chin from the beginning to about 9.3 s, lips visible. A second person in white passes in the background around 5.1–7.9 s.',
    'B handles a microphone near the mouth around 4.5–5.4 s, without covering lips. His far profile around 62.4–69.6 s still shows lip motion in silhouette.',
    'C remains visible above the monitor in both occlusion intervals. The lifted head at 18.36 s reveals the lips. The monitor moves away to the right around 45 s.',
    'D touches the side of the nose around 20.4–21.6 s and holds the headset near the mouth after 25.16 s. Lips remain sufficiently visible to exclude both. At 34.34–36.30 s the monitor cuts the chin or lower lip, but opening is discernible. At 40 s the monitor is moved away.',
    'Closeup3 includes another person in white at the door around 0–3.7, 9.1–13.8 and 37.0–43.7 s. This is not participant A. An arm at the door around 18–20 s has no identifiable face.',
    'Head movements occurring entirely in unlabelled gaps, including D tilting around 58–60 s, are excluded from supplemental listener actions. No unambiguous supplementary smiles were found.',
    'Official timed head gestures are retained, including a 0.04 s B nod. Some are very subtle or cropped. Treat event hit counts separately from visible duration.',
    'Appearance screening also used source-frame differences at edges on all 2000 frames of each camera. It is not automated facial identification or a frame-by-frame human review.',
]
d['occluded']=table(occlusion_input)
for row in d['occluded']:
    row['detail']=row['reason']
    row['reason']='monitor' if 'monitor' in row['detail'].lower() else 'hand'
d['profile']=table(profile_input)
all_visual=d['occluded']+d['profile']
assert not any(intersects(p,q) for i,p in enumerate(all_visual) for q in all_visual[:i])

manual=[]
for agent,start,end,form,reason in supplement_input:
    valid(agent,start,end)
    assert not any(overlap(start,end,x,y)>0. for x,y in d['spoken'][agent])
    row=dict(agent=agent,start=start,end=end,form=form,kind='visual_listener_action',
             source='independent_visual_review',reason=reason)
    assert not any(intersects(row,r) for r in d['gestures']+manual)
    manual.append(row)
d['official_gestures']=d['gestures'][:]
d['gestures']=sorted(d['gestures']+manual,key=sortkey)
d['visual_gestures']=sorted(manual,key=sortkey)
d['presence']={agent:[[0,80]] for agent in 'ABCD'}
d['a_appearance']={'Closeup1':[[0,80]],'Closeup2':[],'Closeup3':[],'Closeup4':[]}
d['source_inspection']={
    'official_base':'es.json','official_sha256':digest(ref),
    'when':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
    'method':'Visual review of source close-ups before looking at edits. Sampled full-frame contact sheets and denser checks at event boundaries. These estimates are not frame-perfect or a privacy guarantee.',
    'gestures':'AMI head and official_gestures are unchanged. gestures adds non-overlapping, clearly visible changes in listener orientation or expression. No attribution of gaze targets or intentions. Not all movement is a reaction.',
    'occluded':'A hand or an object clearly covering the lip area. Excludes chin-resting, holding a microphone alongside lips, and ordinary profile views.',
    'profile':'Conservative manual intervals when lip opening is difficult to discern due to framing, angle, looking down or dipping below the frame. Excludes visible lateral lips. Disjoint from occluded for the same seat.',
    'presence':'a_appearance maps cameras to times A was identifiable. Partial cropping of a visible subject with torso still present is not an offscreen event.',
    'notes':notes,'source':{}
}
for agent,cam in d['camera'].items():
    fn=source/(cam+'.avi'); m=json.loads(fn.with_suffix('.json').read_text('utf8'))
    cap=cv2.VideoCapture(str(fn))
    assert m['verified_original_frames']==m['frame_count']==cap.get(7)==2000
    assert m['frame_start']==0 and m['fps']==cap.get(5)==25
    assert cap.get(3)==352 and cap.get(4)==288
    cap.release()
    d['source_inspection']['source'][cam]={'sha256':digest(fn),'name':fn.name,'metadata':m}
out=root/'reference.json'
with out.open('x',encoding='utf-8') as f: json.dump(d,f,indent=2,ensure_ascii=False)
assert json.loads(out.read_text(encoding='utf-8'))==d
print(out,digest(out))
for k in ['occluded','profile','official_gestures','visual_gestures','gestures']:
    print(k,len(d[k]))
    for agent in 'ABCD':
        items=[r for r in d[k] if r['agent']==agent]
        if items:
            print(' ',agent,len(items),'total',round(sum(r['end']-r['start'] for r in items),3),'spoken',round(sum(r.get('spoken_s',0.) for r in items),3),'exclusive',round(sum(r.get('solo_s',0.) for r in items),3))
