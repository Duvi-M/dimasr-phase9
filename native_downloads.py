"""Colab-only pinned public downloads. Never fetch annotated test data or private weights."""
import argparse,hashlib,json,os,subprocess,sys,time,urllib.request,zipfile
from pathlib import Path,PurePosixPath
from common import ROOT,OUT,sha,dump,config

def runtime_only():
 if not str(ROOT).startswith('/content/'):raise RuntimeError('Public assets must be downloaded inside Colab, not on Mac')

def fetch(url,target,expected,size):
 if target.exists():
  if target.stat().st_size==size and sha(target)==expected:return
  raise RuntimeError(f'Existing file fails checksum; preserve and investigate: {target}')
 target.parent.mkdir(parents=True,exist_ok=True);part=target.with_name(target.name+'.part')
 for attempt in range(3):
  try:
   with urllib.request.urlopen(url,timeout=60) as r,part.open('wb') as f:
    total=0
    while b:=r.read(1024*1024):
     total+=len(b)
     if total>size:raise ValueError('Unexpected source size')
     f.write(b)
   if part.stat().st_size!=size or sha(part)!=expected:raise ValueError('Pinned source checksum mismatch')
   os.replace(part,target);return
  except OSError:
   if attempt==2:raise
   time.sleep(2**attempt)

def datasets():
 runtime_only();manifest=config('data_sources.json');results=[]
 for e in manifest['train_dev']:
  assert '/DimABSA/DimABSA2026/'+e['revision']+'/' in e['url']
  assert e['split'] in ['train','dev']
  p=ROOT/e['path'];fetch(e['url'],p,e['sha256'],e['bytes'])
  rr=[json.loads(l) for l in p.read_text().splitlines()];ids=[r['ID'] for r in rr]
  assert len(rr)==e['records'] and len(ids)==len(set(ids))
  assert hashlib.sha256(json.dumps(ids,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()==e['ids_sha256']
  assert sorted(set(k for r in rr for k in r))==e['schema_keys']
  results.append({'dataset':e['dataset'],'split':e['split'],'sha256':sha(p),'records':len(rr)})
 from phase9_protocol import verify_groups
 counts=verify_groups();dump(OUT/'data_download_verification.json',{'files':results,'groups':counts,'test_downloads':0});print('Verified20 official train/dev files and exact grouped splits. Test inputs require the small sanitized bundle.')

def small_assets(archive):
 expected=config('small_assets.json');assert sha(archive)==expected['sha256'],'Wrong small baseline/input bundle'
 entries=config('data_sources.json')['test_inputs'];c8=config('candidate8.json')
 allowed={e['local_path']:e['input_sha256'] for e in entries.values()};allowed['baseline/'+c8['filename']]=c8['sha256']
 with zipfile.ZipFile(archive) as z:
  assert len(z.namelist())==len(allowed) and set(z.namelist())==set(allowed) and z.testzip() is None
  for name,h in allowed.items():
   b=z.read(name);assert hashlib.sha256(b).hexdigest()==h
   p=ROOT/name
   if p.exists():assert sha(p)==h
   else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
 for n,e in entries.items():
  rr=[json.loads(l) for l in (ROOT/e['local_path']).read_text().splitlines()]
  assert all(set(r)=={'ID','Text','Aspect'} for r in rr)
  assert len(rr)==e['records'] and sum(len(r['Aspect']) for r in rr)==e['aspects']
 from validate_submission import validate
 result=validate(ROOT/'baseline'/c8['filename'],ROOT/'data/official_test_inputs_v1')
 with zipfile.ZipFile(ROOT/'baseline'/c8['filename']) as z:
  for name,h in c8['members'].items():assert hashlib.sha256(z.read(name)).hexdigest()==h
 dump(OUT/'candidate8_verification.json',result|{'sha256':c8['sha256'],'test_inputs_are_label_free':True});print(json.dumps(result))

def models_worker():
 runtime_only();os.environ.pop('HF_HUB_OFFLINE',None);os.environ.update(HF_HUB_DOWNLOAD_TIMEOUT='60',HF_HUB_ETAG_TIMEOUT='20',HF_HUB_DISABLE_XET='1')
 from huggingface_hub import model_info,hf_hub_download
 from phase9_model import get_tokenizer
 manifest=config('models.json');record={}
 for key,e in manifest.items():
  assert model_info(e['repo_id'],revision=e['revision'],timeout=20).sha==e['revision']
  folder=ROOT/e['directory'];folder.mkdir(parents=True,exist_ok=True)
  for name,info in e['files'].items():
   target=folder/name
   if not target.exists():hf_hub_download(e['repo_id'],name,revision=e['revision'],local_dir=folder,etag_timeout=20)
   assert target.stat().st_size==info['bytes'] and sha(target)==info['sha256'],f'Public file hash mismatch:{key}/{name}'
  tok=get_tokenizer('xlmr_control' if key=='xlmr' else 'opinion')
  if key=='mdeberta':
   import sentencepiece
   sp=sentencepiece.SentencePieceProcessor(model_file=str(folder/'spm.model'))
   assert all(tok.convert_tokens_to_ids(sp.id_to_piece(i))==i for i in range(sp.get_piece_size()))
   tok.backend_tokenizer.save(str(folder/'tokenizer.json'))
   assert sha(folder/'tokenizer.json')==e['generated_tokenizer_sha256'],'Corrected tokenizer differs from verified historical tokenizer'
   tok=get_tokenizer('opinion')
  assert tok.is_fast
  for text,aspect in [('The food was good but service slow.','service'),('Хезмәт күрсәтү бик яхшы.','Хезмәт'),('Їжа була чудова.','Їжа')]:
   enc=tok(text,aspect,max_length=256,truncation='only_first',return_offsets_mapping=True)
   assert sum(x==1 for x in enc.sequence_ids())>0
  record[key]={'revision':e['revision'],'public_hashes_verified':True,'fast_tokenizer':True,'pair_aspect_preserved':True}
 dump(OUT/'pretrained_provenance.json',record);print(json.dumps(record,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['data','models','models-worker','small-assets']);p.add_argument('--archive',type=Path);a=p.parse_args()
 if a.action=='data':datasets()
 elif a.action=='small-assets':small_assets(a.archive)
 elif a.action=='models-worker':models_worker()
 else:subprocess.run([sys.executable,__file__,'models-worker'],check=True,timeout=1800)
