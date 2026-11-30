"""Generate only gated replacements; immutable Candidate8 supplies all unaffected bytes."""
import gc,json,zipfile,time
import numpy as np
from common import ROOT,OUT,config,sha,dump
from colab_runtime import require_verified_environment
from validate_submission import DATASETS,validate

def main():
 require_verified_environment()
 from phase9_evaluate import checkpoint
 from phase9_model import Model,get_tokenizer,predict
 import torch
 info=config('candidate8.json');base=ROOT/'baseline'/info['filename'];assert sha(base)==info['sha256'];inputs=ROOT/'data/official_test_inputs_v1';validate(base,inputs)
 selected={}
 for n in ['rus_restaurant','ukr_restaurant']:
  a=OUT/'evaluations'/n/'assessment.json';p=OUT/f'production_{n}.json'
  if a.exists() and p.exists() and json.loads(a.read_text())['passed']:selected[n]=json.loads(p.read_text())
 if not selected:print('No justified replacement; Candidate8 unchanged');return
 signature={n:[sha(OUT/'runs'/t/'completion.json') for t in v['tags']] for n,v in selected.items()}
 for existing in OUT.glob('candidate_native_*.json'):
  previous=json.loads(existing.read_text())
  if previous['signature']==signature:assert sha(ROOT/previous['path'])==previous['sha256'];print('Reuse validated candidate',previous['path']);return
 rawfiles={};audit={}
 with zipfile.ZipFile(base) as z:
  for n in DATASETS:
   member=f'subtask_1/pred_{n}.jsonl';raw=z.read(member)
   if n in selected:
    inputpath=inputs/f'{n}.jsonl';assert sha(inputpath)==config('data_sources.json')['test_inputs'][n]['input_sha256']
    rr=[json.loads(l) for l in inputpath.read_text().splitlines()];assert all(set(r)=={'ID','Text','Aspect'} for r in rr)
    data=[{'text':r['Text'],'aspect':a} for r in rr for a in r['Aspect']];pp=[]
    for tag in selected[n]['tags']:
     cp=checkpoint(tag);vv=[]
     for repeat in range(2):
      model=Model.load_model(cp,'opinion','cuda');vv.append(predict(model,data,get_tokenizer('opinion',cp),'cuda'));del model;gc.collect();torch.cuda.empty_cache()
     assert np.array_equal(vv[0],vv[1]),'Inference reload changed predictions';pp.append(vv[0])
    pred=np.round(np.clip(np.mean(pp,axis=0),1,9),2);assert np.isfinite(pred).all();cursor=0;out=[]
    for r in rr:
     aspects=[]
     for aspect in r['Aspect']:
      v,a=pred[cursor];cursor+=1;aspects.append({'Aspect':aspect,'VA':f'{v:.2f}#{a:.2f}'})
     out.append({'ID':r['ID'],'Aspect_VA':aspects})
    raw=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out).encode()
   else:assert raw==z.read(member)
   rawfiles[member]=raw;audit[n]={'unchanged_from_candidate8':raw==z.read(member)}
 stem='candidate_native_'+str(time.time_ns());target=OUT/(stem+'.zip')
 with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
  for member,raw in sorted(rawfiles.items()):z.writestr(member,raw)
 result=validate(target,inputs)
 with zipfile.ZipFile(target) as z:assert z.testzip() is None and len(z.namelist())==10
 dump(OUT/(stem+'.json'),{'path':str(target.relative_to(ROOT)),'sha256':sha(target),'baseline_sha256':info['sha256'],'signature':signature,'files':audit,'validation':result,'uploaded':False});print('Locally validated',target)
if __name__=='__main__':main()
