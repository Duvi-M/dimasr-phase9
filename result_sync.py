"""Publish small results to an explicit new Git branch; never checkpoints or secrets."""
import argparse,json,os,shutil,subprocess,tempfile,time
from pathlib import Path
from common import ROOT,OUT,sha,dump
ALLOWED={'.json','.jsonl','.log','.npy','.npz','.png','.md','.zip','.ipynb'}

def collect():
 selected=[]
 for p in OUT.rglob('*'):
  if p.is_symlink():raise RuntimeError('Symlink in results')
  if not p.is_file():continue
  parts=p.relative_to(OUT).parts
  if any(x in parts for x in ['pretrained','checkpoint_store','source_snapshot']):continue
  if p.suffix not in ALLOWED:continue
  if p.suffix=='.zip' and not p.name.startswith('candidate_native_'):continue
  if p.stat().st_size>32*1024*1024:raise RuntimeError(f'Result exceeds32MiB; excluded from source Git:{p.name}')
  selected.append(p)
 if sum(p.stat().st_size for p in selected)>64*1024*1024:raise RuntimeError('Result batch exceeds64MiB; select smaller evidence instead of committing checkpoints')
 return selected

def publish():
 files=collect()
 if not files:raise RuntimeError('No actual results to publish')
 origin=subprocess.check_output(['git','remote','get-url','origin'],cwd=ROOT,text=True).strip()
 from urllib.parse import urlsplit
 u=urlsplit(origin)
 if u.scheme!='https' or u.username or u.password or u.query or u.fragment:raise RuntimeError('Use an HTTPS remote without embedded credentials')
 # Temporary separate clone leaves checked-out experiment code and its revision unchanged.
 with tempfile.TemporaryDirectory(prefix='dimasr-results-') as d:
  work=Path(d)/'repo';subprocess.run(['git','-c','credential.helper=','clone','--quiet','--depth','1',origin,str(work)],check=True,timeout=120)
  branch='results/colab-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'-'+str(time.time_ns()%1_000_000)
  subprocess.run(['git','checkout','-b',branch],cwd=work,check=True,capture_output=True)
  target=work/'results'/branch.split('/')[-1];target.mkdir(parents=True)
  metadata={}
  for p in files:
   rel=p.relative_to(OUT);dst=target/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst);metadata[str(rel)]={'bytes':p.stat().st_size,'sha256':sha(p)}
  source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
  dump(target/'result_manifest.json',{'source_commit':source_commit,'files':metadata,'model_weights_included':False,'public_test_labels_used':False})
  subprocess.run(['git','add','--','results'],cwd=work,check=True)
  subprocess.run(['git','-c','user.name=DimASR Colab runtime','-c','user.email=dimasr-colab@localhost','commit','-m','Save verified Colab Phase9 execution evidence'],cwd=work,check=True,capture_output=True)
  subprocess.run(['git','-c','credential.helper=','push','origin','HEAD:refs/heads/'+branch],cwd=work,check=True,timeout=180)
  # Read back the remote ref; do not report a successful publish solely on a local commit.
  commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=work,text=True).strip()
  remote=subprocess.check_output(['git','-c','credential.helper=','ls-remote','origin','refs/heads/'+branch],cwd=work,text=True,timeout=60).split()
  if not remote or remote[0]!=commit:raise RuntimeError('Pushed branch not verified remotely')
  result={'status':'published_and_remote_ref_verified','branch':branch,'commit':commit,'files':len(files),'source_commit':source_commit}
  dump(OUT/'last_git_result_publish.json',result);print(json.dumps(result,indent=2));return result
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--publish',action='store_true');args=a.parse_args()
 if args.publish:publish()
 else:print(json.dumps({'status':'preview_only','files':[str(p.relative_to(OUT)) for p in collect()],'bytes':sum(p.stat().st_size for p in collect())},indent=2))
