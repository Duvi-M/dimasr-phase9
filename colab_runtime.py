"""CUDA-only execution and bounded Drive persistence. No tunnels or Mac dependencies."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
from common import ROOT,OUT,sha as digest,dump as atomic_json
GIB=2**30

def require_cuda():
 import torch
 if not torch.cuda.is_available() or not str(ROOT).startswith('/content/'):raise RuntimeError('Run only on a Colab NVIDIA GPU; no Mac/CPU training fallback')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.set_float32_matmul_precision('highest');return 'cuda'
def persistent_path():
 p=Path(os.environ['DIMASR_PERSISTENT_ROOT']).resolve();drive=Path('/content/drive/MyDrive')
 if not drive.is_dir() or not p.is_relative_to(drive):raise RuntimeError('Mount Google Drive; use a dedicated Phase9_NATIVE folder')
 p.mkdir(parents=True,exist_ok=True);return p

def quota():
 py=os.environ.get('DIMASR_COLAB_KERNEL_PYTHON')
 if not py:raise RuntimeError('Set Colab kernel Python and authorize Drive quota metadata before training')
 r=subprocess.run([py,str(ROOT/'drive_quota.py')],capture_output=True,text=True,timeout=60)
 if r.returncode:raise RuntimeError('Drive quota query failed. Authorize google.colab.auth and rerun quota check before training. '+r.stderr[-500:])
 return json.loads(r.stdout)
def files(root):
 for p in Path(root).rglob('*'):
  if p.is_symlink():raise RuntimeError('Symlink in persistence tree')
  if p.is_file():yield p

def capacity(extra):
 p=persistent_path();q=quota();used=sum(f.stat().st_size for f in files(p));budget=int(os.environ.get('DIMASR_DRIVE_BUDGET_BYTES','14000000000'));reserve=512*1024*1024
 if used+extra>budget or q['free_bytes']<extra+reserve:
  raise RuntimeError(f'Drive capacity guard: project uses{used}bytes; next safe peak needs{extra}additional bytes; actual free{q["free_bytes"]}; project cap{budget}. No checkpoint deleted. Full recovery+best requires about9.4GB peak extra before a fresh run. Explicit alternatives: choose best_only (no exact recovery after runtime loss), or retire already-evaluated native comparison checkpoints after verifying predictions. Never increase the account quota implicitly.')
 return dict(q,project_used_bytes=used,project_cap_bytes=budget,planned_additional_bytes=extra)
def preflight(run_dir=None):
 mode=os.environ.get('DIMASR_DRIVE_MODE','full')
 if mode not in ['full','best_only']:raise ValueError('Choose full or best_only explicitly')
 remote=persistent_path()/Path(run_dir).resolve().relative_to(ROOT) if run_dir else None
 existing=sum(f.stat().st_size for f in files(remote)) if remote and remote.exists() else 0
 q=capacity(max(0,(9_400_000_000 if mode=='full' else 2_400_000_000)-existing))
 if mode=='best_only':print('Explicit BEST_ONLY policy: selected inference persisted; optimizer/scheduler/RNG stay runtime-local. Runtime loss requires a fresh run ID, not exact resume.',flush=True)
 print('Drive preflight',json.dumps(q),flush=True);return q

def code_hashes():return {str(p.relative_to(ROOT)):digest(p) for p in sorted([*ROOT.glob('*.py'),*(ROOT/'config').glob('*.json'),ROOT/'requirements_colab.txt'])}
def require_verified_environment():
 require_cuda();p=OUT/'environment_verified.json'
 if not p.exists():raise RuntimeError('Run notebook environment verification before training')
 e=json.loads(p.read_text())
 if time.time()-e['time_unix']>86400 or e['source_sha256']!=code_hashes():raise RuntimeError('Environment verification is stale or source changed; rerun verification')
 import torch
 if e['gpu']!=torch.cuda.get_device_name(0):raise RuntimeError('GPU changed; rerun environment verification')

def copy_verified(src,dst):
 src=Path(src);dst=Path(dst)
 if dst.exists() and dst.stat().st_size==src.stat().st_size and digest(dst)==digest(src):return
 dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_name(dst.name+'.sync_tmp');shutil.copyfile(src,tmp)
 if digest(src)!=digest(tmp):raise RuntimeError('Drive verification failed; original retained')
 os.replace(tmp,dst)

def sync_run(run):
 from checkpoint_retention import CheckpointStore
 run=Path(run).resolve();assert run.is_relative_to(OUT/'runs');persist=persistent_path();remote=persist/run.relative_to(ROOT);store=CheckpointStore(run/'checkpoint_store');state=store._state();active=set(state['production'].values());mode=os.environ.get('DIMASR_DRIVE_MODE','full')
 if state.get('best'):active.add(state['best']['object'])
 if mode=='full' and state.get('recovery'):active.add(state['recovery'])
 selected=[]
 for token in active:
  folder,meta=store._verified_object(token);selected.extend(files(folder))
 selected.extend(f for f in files(run) if 'checkpoint_store' not in f.relative_to(run).parts)
 audit=run/'checkpoint_store/audit.jsonl'
 if audit.exists():selected.append(audit)
 needed=sum(f.stat().st_size for f in selected if not (remote/f.relative_to(run)).exists() or digest(f)!=digest(remote/f.relative_to(run)))+2_000_000
 capacity(needed)
 prior_path=remote/'checkpoint_store/store.json';prior=json.loads(prior_path.read_text()) if prior_path.exists() else None
 if prior and prior['id']!=state['id']:raise RuntimeError('Refuse to overwrite another checkpoint owner')
 for f in selected:copy_verified(f,remote/f.relative_to(run))
 remote_state=dict(state);remote_state['recovery']=state['recovery'] if mode=='full' else None;remote_state['retired']=[]
 for d in ['objects','staging']:(remote/'checkpoint_store'/d).mkdir(parents=True,exist_ok=True)
 atomic_json(prior_path,remote_state);remote_store=CheckpointStore(remote/'checkpoint_store')
 for token in active:remote_store._verified_object(token)
 old=set((prior or {}).get('production',{}).values())
 if prior and prior.get('best'):old.add(prior['best']['object'])
 if prior and prior.get('recovery'):old.add(prior['recovery'])
 for token in old-active:
  folder,meta=remote_store._verified_object(token)
  with (remote/'drive_retention.jsonl').open('a') as log:log.write(json.dumps({'retired':token,'files':meta['files'],'reason':'Verified replacement committed; same owned native run'})+'\n')
  shutil.rmtree(folder)
 atomic_json(remote/'persistence_complete.json',{'mode':mode,'owner':state['id'],'active':sorted(active),'time_unix':time.time(),'checkpoint_hashes_verified':True})
 return remote

def sync_all():
 persist=persistent_path();selected=[]
 for p in files(OUT):
  rel=p.relative_to(OUT)
  if any(x in rel.parts for x in ['checkpoint_store','pretrained','source_snapshot']):continue
  if p.suffix not in ['.json','.jsonl','.log','.npy','.npz','.png','.md','.zip','.ipynb']:continue
  if p.stat().st_size>64*1024*1024:raise RuntimeError('Unexpected large result; do not persist environment/cache')
  selected.append(p)
 capacity(sum(p.stat().st_size for p in selected)+2_000_000)
 for p in selected:copy_verified(p,persist/p.relative_to(ROOT))
 return {'small_files':len(selected),'checkpoint_policy':'Separate sync_run; public model cache never copied'}

def restore():
 from checkpoint_retention import CheckpointStore
 persist=persistent_path();source=persist/OUT.relative_to(ROOT)
 if not source.exists():return []
 restored=[]
 for run in sorted((source/'runs').glob('*')):
  if not (run/'persistence_complete.json').exists():continue
  store=CheckpointStore(run/'checkpoint_store');state=store._state();mark=json.loads((run/'persistence_complete.json').read_text())
  dest=ROOT/run.relative_to(persist)
  if (dest/'completion.json').exists():continue
  local_state_path=dest/'checkpoint_store/store.json'
  if local_state_path.exists():
   local=CheckpointStore(dest/'checkpoint_store');local_state=local._state()
   if local_state['id']!=state['id']:raise RuntimeError('Local and Drive run ownership conflict')
   token=local_state.get('recovery')
   if token:
    _,meta=local._verified_object(token)
    remote_token=state.get('recovery')
    remote_step=store._verified_object(remote_token)[1]['metadata']['step'] if remote_token else -1
    if meta['metadata']['step']>=remote_step:
     restored.append(run.name+': reused newer/equal local recovery');continue
  if not (run/'completion.json').exists() and not state.get('recovery'):
   raise RuntimeError(f'{run.name}: best_only snapshot cannot resume optimizer state. Keep it and start a separately named fresh experiment.')
  for token in mark['active']:store._verified_object(token)
  dest=ROOT/run.relative_to(persist)
  if (dest/'completion.json').exists():continue
  for f in sorted(files(run),key=lambda x:x.name in ['store.json','completion.json']):copy_verified(f,dest/f.relative_to(run))
  for name in ['objects','staging']:(dest/'checkpoint_store'/name).mkdir(exist_ok=True)
  restored.append(run.name)
 for f in files(source):
  if 'runs' in f.relative_to(source).parts or f.name=='environment_verified.json':continue
  dest=ROOT/f.relative_to(persist)
  if dest.exists() and f.suffix=='.zip' and digest(dest)!=digest(f):raise RuntimeError('Immutable candidate conflict')
  copy_verified(f,dest)
 return restored
