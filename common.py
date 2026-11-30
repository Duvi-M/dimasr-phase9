import hashlib,json,os
from pathlib import Path
ROOT=Path(os.environ.get('DIMASR_PROJECT_ROOT',Path(__file__).resolve().parent)).resolve()
OUT=ROOT/'outputs/phase9_cuda_native_v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def config(name):return json.loads((ROOT/'config'/name).read_text())
