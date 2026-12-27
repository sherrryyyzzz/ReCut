from configs import local
from backend import projects
import json,sys
doc=json.loads((local.CACHE/'temp'/'realrun'/sys.argv[1]/'doc.json').read_text(encoding='utf8'))
for s in doc['shots']:
 for b in s.get('bodies',[]):
    print(s["id"],b["id"],b['person'],b.get('anchor') or '-',b['start'],b['end'],b['samples'],*[round(a,2) for a in b['path']['points'][0][1:]],'vs', b.get('possible'),b.get('similarity'))
doc['settings']['blocked']=['p1']
ss,pp=projects.decisions(doc)
print('actions',[(x['id'],x['action'],x.get('use')) for x in pp if x['action']!='keep'])
print('holds',[(s['id'],s['hold']) for s in ss if s.get('hold')])
