"""Optional fresh CUDA runs after environment/quota verification; no automatic Mac work."""
import argparse,json,math,subprocess,sys,time
from common import ROOT,OUT,dump
from colab_runtime import require_verified_environment,restore,sync_all

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['rus_restaurant','ukr_restaurant'],required=True);p.add_argument('--stage',choices=['train','evaluate','refit'],required=True);a=p.parse_args();require_verified_environment();restore();n=a.dataset
 def run(script,args,tag):
  log=OUT/'logs'/f'{tag}_{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
  with log.open('x') as f:r=subprocess.run([sys.executable,'-u',str(ROOT/script),*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
  print(log.read_text(errors='replace'),flush=True)
  if r.returncode:raise RuntimeError(f'{script} failed; logs preserved:{log}')
  sync_all()
 def train(variant,seed,tag,steps=None):
  if (OUT/'runs'/tag/'completion.json').exists():print('Reuse completed native run',tag);return
  import datetime
  protocol=json.loads((OUT/'protocol.json').read_text());cutoff=datetime.datetime.fromisoformat(protocol['production_cutoff_utc'])
  if datetime.datetime.now(datetime.timezone.utc)>=cutoff:raise RuntimeError('Original Phase9 production reserve reached; no new training started')
  args=['--dataset',n,'--variant',variant,'--seed',str(seed),'--run-id',tag]
  if steps:args+=['--production','--production-steps',str(steps)]
  run('phase9_train.py',args,tag)
 try:
  if a.stage=='train':
   for variant,policy in [('xlmr_control','xlmr_control'),('opinion','opinion_monolingual')]:
    for seed in [2026,2027]:train(variant,seed,f'{n}_{policy}_s{seed}')
  elif a.stage=='evaluate':
   for stage in ['selection','assessment']:run('phase9_evaluate.py',['--dataset',n,'--stage',stage],n+'_'+stage)
  else:
   assessment=json.loads((OUT/'evaluations'/n/'assessment.json').read_text())
   if not assessment['passed']:print('Frozen gate failed; Candidate8 preserved');return
   from phase9_protocol import rows
   tags=[];durations=[]
   for seed,source in zip([2026,2027],assessment['tags']):
    c=json.loads((OUT/'runs'/source/'completion.json').read_text());steps=math.ceil(c['selected_step']*len(rows('all',n))/len(rows('fit',n)));tag=f'production_{n}_opinion_monolingual_s{seed}'
    train('opinion',seed,tag,steps);tags.append(tag);durations.append({'seed':seed,'selected_step':c['selected_step'],'production_steps':steps})
   dump(OUT/f'production_{n}.json',{'dataset':n,'variant':'opinion','tags':tags,'durations':durations,'initialization':'public pretrained; no private teacher'})
   run('native_candidate.py',[],n+'_candidate')
 finally:sync_all()
if __name__=='__main__':main()
