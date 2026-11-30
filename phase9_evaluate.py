"""Locked ensemble choice on selection, then one matched grouped assessment."""
import argparse,json,gc
import numpy as np,torch
from phase9_protocol import ROOT,OUT,rows,dump
from metrics import paired
from metrics import score
from colab_runtime import require_cuda,require_verified_environment

def completion(tag):return json.loads((OUT/'runs'/tag/'completion.json').read_text())
def checkpoint(tag):
 c=completion(tag);v=c.get('checkpoint') or c.get('selected_checkpoint');p=__import__('pathlib').Path(v);return p if p.is_absolute() else ROOT/p

def infer(tag,part,n):
 path=OUT/'runs'/tag/f'{part}_final.npy'
 if path.exists():return np.load(path)
 from phase9_model import Model,get_tokenizer,predict
 c=completion(tag);variant=c.get('variant',c.get('config',{}).get('variant'));cp=checkpoint(tag);device=require_cuda();m=Model.load_model(cp,variant,device);tok=get_tokenizer(variant,cp);pred=predict(m,rows(part,n),tok,device);np.save(path,pred);del m;gc.collect();torch.cuda.empty_cache();return pred

def baseline(n,part):
 if n not in ['rus_restaurant','ukr_restaurant']:raise ValueError('Native workflow preserves Candidate8 Tatar; its private deployed-transfer baseline is not bundled')
 lock=OUT/f'baseline_{n}_lock.json'
 if not lock.exists():
  y=np.array([r['target'] for r in rows('selection',n)]);metrics={str(s):score(y,infer(f'{n}_xlmr_control_s{s}','selection',n)) for s in [2026,2027]};chosen=min(metrics,key=lambda s:metrics[s]['rmse']);dump(lock,dict(seed=int(chosen),selection_metrics=metrics,rule='Stronger individual HeadA seed by selection only; no assessment used'))
 s=json.loads(lock.read_text())['seed'];return infer(f'{n}_xlmr_control_s{s}',part,n)
def candidates(n):
 return {'monolingual':[f'{n}_opinion_monolingual_s{s}' for s in [2026,2027]]}
def main():
 require_verified_environment()
 a=argparse.ArgumentParser();a.add_argument('--dataset',required=True);a.add_argument('--stage',choices=['selection','assessment'],required=True);args=a.parse_args();n=args.dataset;assert n in ['rus_restaurant','ukr_restaurant'];dest=OUT/'evaluations'/n;dest.mkdir(parents=True,exist_ok=True);existing=dest/('selection_lock.json' if args.stage=='selection' else 'assessment.json')
 if existing.exists():print('Reusing immutable',existing);return
 if args.stage=='assessment' and not (dest/'selection_lock.json').exists():raise RuntimeError('Freeze selection before opening assessment')
 data=rows(args.stage,n);y=np.array([r['target'] for r in data]);base=baseline(n,args.stage);bm=score(y,base);torch.set_num_threads(4)
 if args.stage=='selection':
  metrics={}
  for name,tags in candidates(n).items():
   pp=[infer(t,'selection',n) for t in tags];m=score(y,np.mean(pp,axis=0));metrics[name]=dict(tags=tags,seeds=[score(y,p) for p in pp],ensemble=m)
  selected=min(metrics,key=lambda k:metrics[k]['ensemble']['rmse']);v='opinion';m=metrics[selected]['ensemble'];eligible=bm['rmse']-m['rmse']>=.05 and all(m[k]<=bm[k]+.05 for k in ['valence_rmse','arousal_rmse']);dump(dest/'selection_lock.json',dict(dataset=n,variant=v,policy=selected,tags=metrics[selected]['tags'],eligible=eligible,baseline=bm,metrics=metrics,assessment_used=False));print(n,'SELECTION',selected,eligible,m,flush=True)
 else:
  lock=json.loads((dest/'selection_lock.json').read_text());pp=[infer(t,'assessment',n) for t in lock['tags']];mean=np.mean(pp,axis=0);m=score(y,mean);sm=[score(y,p) for p in pp];u=paired(data,mean,base);passed=lock['eligible'] and u['delta']<=-.05 and u['ci95'][1]<0 and all(m[k]<=bm[k]+.05 for k in ['valence_rmse','arousal_rmse']) and all(x['rmse']<=bm['rmse'] for x in sm);result=dict(dataset=n,variant=lock['variant'],policy=lock['policy'],tags=lock['tags'],passed=passed,baseline=bm,seeds=sm,ensemble=m,uncertainty=u,macro_delta=u['delta']/10,macro_ci=(np.array(u['ci95'])/10).tolist(),bias=(mean-y).mean(0).tolist(),prediction_std=mean.std(0).tolist(),gold_std=y.std(0).tolist(),negative_transfer=m['rmse']>bm['rmse'],scope='Existing previously studied Phase9 grouped partition; fresh CUDA model cohort only. Conditional fitted-model uncertainty, not an independent new holdout or an official score.')
  result['locked_ablation_assessment']={}
  for policy,tags in candidates(n).items():
   ap=[infer(t,'assessment',n) for t in tags];av=np.mean(ap,axis=0);result['locked_ablation_assessment'][policy]=dict(seeds=[score(y,p) for p in ap],ensemble=score(y,av),uncertainty=paired(data,av,base),not_used_to_change_selection=True)
  if n!='tat_restaurant':
   ctrl=[infer(f'{n}_xlmr_control_s{s}','assessment',n) for s in [2026,2027]];result['headA_ensemble']=score(y,np.mean(ctrl,axis=0))
  np.savez_compressed(dest/'assessment_predictions.npz',baseline=base,ensemble=mean,seed2026=pp[0],seed2027=pp[1]);dump(dest/'assessment.json',result);print(n,'ASSESSMENT',passed,m,u,flush=True)
if __name__=='__main__':main()
