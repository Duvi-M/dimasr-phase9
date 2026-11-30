"""Exact existing grouped membership; distinct namespace and fresh public initialization."""
import json,functools,collections,math
from common import ROOT,OUT,sha,dump,config
NAMES=['tat_restaurant','rus_restaurant','ukr_restaurant']
@functools.lru_cache(None)
def rows(part,name):
 groups=config('groups.json')[name];protocol=config('protocol.json');p=ROOT/'data/multilingual'/name/'train.jsonl'
 assert sha(p)==groups['train_sha256'],'Training data changed'
 result=[];index=0;positions=collections.Counter()
 for line in p.read_text().splitlines():
  r=json.loads(line);anns=r['Aspect_VA'] if 'Aspect_VA' in r else r['Quadruplet']
  for a in anns:
   y=list(map(float,a['VA'].split('#')));assert len(y)==2 and all(math.isfinite(v) for v in y)
   if not all(1<=v<=9 for v in y):continue
   g=groups['groups'][index];pos=positions[r['ID']];positions[r['ID']]+=1
   item=dict(dataset=name,index=index,id=r['ID'],text=r['Text'],aspect=a['Aspect'],target=y,opinion=a.get('Opinion','NULL'),group=g,position=pos)
   if part=='all' or protocol['partition'][g]==part:result.append(item)
   index+=1
 assert index==len(groups['groups']),'Annotation order/count differs'
 return result

def verify_groups():
 sets={k:set() for k in ['fit','selection','assessment']};counts={}
 for n in config('groups.json'):
  counts[n]={}
  for k in sets:
   rr=rows(k,n);sets[k].update(r['group'] for r in rr);counts[n][k]=len(rr)
 assert all(not sets[a]&sets[b] for a,b in [('fit','selection'),('fit','assessment'),('selection','assessment')])
 OUT.mkdir(parents=True,exist_ok=True);target=OUT/'protocol.json'
 if target.exists():assert sha(target)==sha(ROOT/'config/protocol.json'),'Frozen protocol changed'
 else:target.write_bytes((ROOT/'config/protocol.json').read_bytes())
 dump(OUT/'group_verification.json',dict(disjoint=True,counts=counts,source='Original Phase9 grouped membership; group names SHA256-encoded only'))
 return counts
