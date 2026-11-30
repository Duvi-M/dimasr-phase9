"""Phase9 fixed-budget grouped supervised training with verified bounded retention.

No assessment examples are loaded. Every fit row is traversed in shuffled cycles.
The only periodically retained artifacts are a rolling full recovery checkpoint and
an independently selected best inference checkpoint in CheckpointStore.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
import numpy as np
import torch
from checkpoint_retention import CheckpointStore, GiB
from metrics import score
from colab_runtime import require_cuda,sync_run,require_verified_environment,preflight


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)


def capture_rng(device):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                device=torch.mps.get_rng_state() if device=='mps' else torch.cuda.get_rng_state_all() if device=='cuda' else None)


def restore_rng(value,device):
    random.setstate(value['python']);np.random.set_state(value['numpy']);torch.set_rng_state(value['torch'])
    if device=='mps':torch.mps.set_rng_state(value['device'])
    elif device=='cuda':torch.cuda.set_rng_state_all(value['device'])


def cleanup_device(device):
    gc.collect()
    if device=='mps':torch.mps.empty_cache()
    elif device=='cuda':torch.cuda.empty_cache()


def main():
    from phase9_protocol import ROOT, OUT, rows
    from phase9_model import Model,batch,predict,get_tokenizer
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',choices=['tat_restaurant','rus_restaurant','ukr_restaurant'],required=True)
    parser.add_argument('--variant',choices=['plain','opinion','xlmr_control'],required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--run-id')
    parser.add_argument('--init-checkpoint',type=Path)
    parser.add_argument('--production',action='store_true')
    parser.add_argument('--production-steps',type=int)
    args=parser.parse_args()
    if args.production:
        if not args.production_steps or args.production_steps<=0:parser.error('--production requires positive --production-steps frozen by the selection protocol')
    elif args.production_steps is not None:parser.error('--production-steps is only for production')
    if args.init_checkpoint:parser.error('Native cohort uses public initialization only; private transfer requires a separate approved protocol')
    if args.dataset=='tat_restaurant':parser.error('Candidate8 Tatar preserved; native comparison is RU/UK only')
    if args.init_checkpoint and args.variant=='xlmr_control':parser.error('Cross-lingual initialization is for the new backbone only')
    name=args.run_id or (('production_' if args.production else '')+args.dataset+'_'+args.variant+'_s'+str(args.seed)+('_init_'+hashlib.sha256(str(args.init_checkpoint).encode()).hexdigest()[:8] if args.init_checkpoint else ''))
    if Path(name).name!=name or name in ['.','..']:parser.error('run-id must be one directory basename')
    directory=OUT/'runs'/name
    if (directory/'completion.json').exists():
        print('REUSE COMPLETED',name,flush=True);return
    directory.mkdir(parents=True,exist_ok=True)
    require_verified_environment()
    preflight(directory)
    device=require_cuda()
    torch.set_num_threads(4)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if device=='mps':torch.mps.manual_seed(args.seed)
    elif device=='cuda':torch.cuda.manual_seed_all(args.seed)
    fit=rows('all' if args.production else 'fit',args.dataset)
    selection=[] if args.production else rows('selection',args.dataset)
    if not fit or (not args.production and not selection):raise ValueError('Empty fit/selection split')
    if selection:assert not {r['group'] for r in fit}&{r['group'] for r in selection}
    steps=args.production_steps if args.production else 800
    if steps*16<len(fit):raise ValueError('Update budget cannot cover every fitting aspect')
    generator=np.random.default_rng(args.seed);order=[]
    while len(order)<steps*16:order.extend(generator.permutation(len(fit)).tolist())
    order=order[:steps*16];order_array=np.asarray(order,dtype=np.int64)
    protocol=json.loads((OUT/'protocol.json').read_text())
    provenance={}
    provenance_path=OUT/'pretrained_provenance.json'
    if not provenance_path.exists():provenance_path=OUT/'model_readiness.json'
    if provenance_path.exists():provenance=json.loads(provenance_path.read_text())
    source_revision='e73636d4f797dec63c3081bb6ed5c7b0bb3f2089' if args.variant=='xlmr_control' else 'a0484667b22365f84929a935b5e50a51f71f159d'
    source_files=[Path(__file__),ROOT/'phase9_model.py',ROOT/'phase9_protocol.py',ROOT/'checkpoint_retention.py']
    config=dict(run=name,dataset=args.dataset,variant=args.variant,seed=args.seed,device=device,
                production=args.production,max_steps=steps,fit_n=len(fit),selection_n=len(selection),
                microbatch=2,effective_batch=16,accumulation=8,max_length=256,learning_rate=2e-5,
                weight_decay=.01,clip_norm=1.,warmup_fraction=.1,evaluation_interval=200,
                checkpoint_policy='One verified rolling recovery plus selected best inference; protected final production inference. Completed recovery retired.',
                selection_rule='Minimum selection joint RMSE among 200-update evaluations after full fitting-row coverage; tie earliest.',
                loss='Mean normalized squared VA error summed over coordinates; opinion adds0.1 token BCE on fitting supervision only',
                bounded=args.variant!='xlmr_control',target='(VA-5)/4',
                protocol_sha256=digest(OUT/'protocol.json'),pretrained_revision=source_revision,pretrained_provenance=provenance,
                source_sha256={p.name:digest(p) for p in source_files},
                order_sha256=hashlib.sha256(order_array.tobytes()).hexdigest(),
                init_checkpoint=str(args.init_checkpoint.resolve().relative_to(ROOT)) if args.init_checkpoint else None,
                migration_policy='Fresh public-pretrained CUDA initialization in distinct namespace. No Mac checkpoint continuation claimed; only this native CUDA run may resume exactly.',
                python=sys.version,torch=torch.__version__,platform=platform.platform(),assessment_used=False)
    if (directory/'config.json').exists():
        previous=json.loads((directory/'config.json').read_text())
        scientific=[k for k in config if k not in ['python','platform']]
        if previous.get('device')!='cuda':raise RuntimeError('Mac optimizer/RNG cannot be resumed here. Use original initialization in a new CUDA run.')
        if any(previous[k]!=config[k] for k in scientific):raise RuntimeError('CUDA recovery configuration/source differs; preserve and inspect before resuming.')
        # Keep original immutable config hash used by the recovery state.
        config=previous
    else:
        write_json(directory/'config.json',config);np.save(directory/'sample_order.npy',order_array)
        snapshot=directory/'source_snapshot';snapshot.mkdir()
        for p in source_files:(snapshot/p.name).write_bytes(p.read_bytes())
    store_path=directory/'checkpoint_store';store=CheckpointStore(store_path,create=not store_path.exists(),reserve_bytes=12*GiB)
    def state():return json.loads((store_path/'store.json').read_text())
    def object_path(token):return store_path/'objects'/token
    if state().get('completed'):
        draft=directory/'completion_draft.json'
        if not draft.exists():raise RuntimeError('Sealed store lacks completion draft; preserve for manual reconciliation')
        store.prune();value=json.loads(draft.read_text());value['disk_usage']=store.usage();write_json(directory/'completion.json',value);sync_run(directory);print('RECOVERED COMPLETION',name,flush=True);return
    current=state();recover=object_path(current['recovery']) if current.get('recovery') else None
    inference=recover/'inference' if recover else args.init_checkpoint
    tokenizer=get_tokenizer(args.variant,checkpoint=inference)
    model=Model.load_model(inference,args.variant,device) if inference else Model(args.variant).to(device)
    if hasattr(model,'source_revision') and model.source_revision!=source_revision:raise RuntimeError('Model pretrained revision differs from locked provenance')
    model.encoder.gradient_checkpointing_enable()
    if hasattr(model.encoder.config,'use_cache'):model.encoder.config.use_cache=False
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01,foreach=False)
    warmup=max(1,math.ceil(.1*steps))
    def schedule(s):return (s+1)/warmup if s<warmup else max(0.,(steps-s)/max(1,steps-warmup))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    history=[];begin=0;elapsed_before=0.;loss_sum=0.;loss_count=0;peak_memory=0;max_norm=0.;reload_checks=[]
    if recover:
        store._verified_object(current['recovery'])
        saved=torch.load(recover/'resume/state.pt',map_location='cpu',weights_only=False)
        if saved['config_sha256']!=digest(directory/'config.json'):raise RuntimeError('Recovery config mismatch')
        if saved['order_sha256']!=config['order_sha256']:raise RuntimeError('Recovery sample order mismatch')
        optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        for group,lr in zip(optimizer.param_groups,scheduler.get_last_lr()):group['lr']=lr
        begin=int(saved['step']);history=saved['history'];elapsed_before=saved['elapsed_seconds'];loss_sum=saved['loss_sum'];loss_count=saved['loss_count'];peak_memory=saved['peak_memory'];max_norm=saved['max_norm'];reload_checks=saved['reload_checks'];restore_rng(saved['rng'],device);del saved
        print('RESUME',name,'after completed update',begin,flush=True)
    started=time.monotonic();reference_rows=fit[:4]
    # References intentionally exclude gold opinion fields at inference.
    reference_rows=[{k:v for k,v in r.items() if k not in ['opinion','target']} for r in reference_rows]
    print(json.dumps(config),flush=True)
    def elapsed():return elapsed_before+time.monotonic()-started
    def publish(kind,step,metric=None):
        mode=model.training;rng_before=capture_rng(device);model.eval()
        reference=predict(model,reference_rows,tokenizer,device)
        if not np.isfinite(reference).all():raise RuntimeError('Nonfinite reload reference')
        state_rng=capture_rng(device)
        def write_inference(path):
            model.save(path,tokenizer);np.save(path/'reload_reference.npy',reference)
            write_json(path/'training_metadata.json',dict(step=step,config_sha256=digest(directory/'config.json'),variant=args.variant,seed=args.seed,dataset=args.dataset,production=args.production))
        def write_resume(path):
            payload=dict(step=step,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                         history=history,elapsed_seconds=elapsed(),loss_sum=loss_sum,loss_count=loss_count,
                         peak_memory=peak_memory,max_norm=max_norm,reload_checks=reload_checks,
                         config_sha256=digest(directory/'config.json'),order_sha256=config['order_sha256'],rng=state_rng)
            torch.save(payload,path/'state.pt')
        def verify(path,resume):
            reload_rng=capture_rng(device);other=None
            try:
                other=Model.load_model(path,args.variant,device);other.eval();tok=get_tokenizer(args.variant,checkpoint=path)
                actual=predict(other,reference_rows,tok,device)
                if actual.shape!=reference.shape or not np.isfinite(actual).all():return False
                error=float(np.max(np.abs(actual-reference)))
                if not np.allclose(actual,reference,atol=1e-5,rtol=0):raise RuntimeError(f'Inference reload mismatch:{error}')
                if resume:
                    st=torch.load(resume/'state.pt',map_location='cpu',weights_only=False,mmap=True)
                    assert st['step']==step and st['scheduler']['last_epoch']==step
                    assert st['config_sha256']==digest(directory/'config.json') and st['order_sha256']==config['order_sha256']
                    assert all(k in st['rng'] for k in ['python','numpy','torch','device'])
                    assert st['optimizer']['state'] and all(int(v['step'])==step for v in st['optimizer']['state'].values())
                    del st
                reload_checks.append(dict(kind=kind,step=step,max_abs_difference=error,resume_state_verified=resume is not None))
                return True
            finally:
                if other is not None:del other
                cleanup_device(device);restore_rng(reload_rng,device)
        try:
            kwargs=dict(write_inference=write_inference,verify=verify,estimated_bytes=(4 if kind=='recovery' else 2)*GiB,metadata=dict(step=step,run=name,selection_rmse=metric))
            if kind=='recovery':kwargs['write_resume']=write_resume
            if kind=='best':kwargs['metric']=metric
            if kind=='production':kwargs['name']='final'
            return store.publish(kind,**kwargs)
        finally:
            restore_rng(rng_before,device);model.train(mode)
    # Crash after recovery publication but before best publication is repairable.
    if begin and not args.production:
        rec=next((r for r in reversed(history) if r['step']==begin),None)
        if rec and rec['unique_fit_examples_seen']==len(fit):publish('best',begin,rec['selection']['rmse'])
    model.train();optimizer.zero_grad(set_to_none=True)
    for step in range(begin+1,steps+1):
        indices=order[(step-1)*16:step*16];value=0.
        for k in range(0,16,2):
            data=[fit[i] for i in indices[k:k+2]]
            inputs,aspect,sentence,target,labels=batch(data,tokenizer,device,args.variant=='opinion')
            outputs,opinion=model(inputs,aspect,sentence);loss=(outputs-target).square().sum(1).mean()
            valid=labels>=0
            if args.variant=='opinion' and bool(valid.any()):loss=loss+.1*torch.nn.functional.binary_cross_entropy_with_logits(opinion[valid],labels[valid])
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
            (loss/8).backward();value+=float(loss.detach())/8
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True));max_norm=max(max_norm,norm);used_lr=optimizer.param_groups[0]['lr'];optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);loss_sum+=value;loss_count+=1
        if device=='mps':peak_memory=max(peak_memory,torch.mps.driver_allocated_memory())
        elif device=='cuda':peak_memory=max(peak_memory,torch.cuda.max_memory_allocated())
        if step%200==0 or step==steps:
            seen=len(set(order[:step*16]));record=dict(step=step,epoch_equivalent=step*16/len(fit),training_loss=loss_sum/loss_count,unique_fit_examples_seen=seen,fit_n=len(fit),coverage_fraction=seen/len(fit),gradient_norm=norm,max_gradient_norm=max_norm,learning_rate=used_lr,elapsed_seconds=elapsed(),peak_device_bytes=peak_memory,gradients_finite=True)
            if not args.production:
                predictions=predict(model,selection,tokenizer,device);gold=np.array([r['target'] for r in selection]);record['selection']=score(gold,predictions);record['prediction_bias']=(predictions-gold).mean(0).tolist();record['prediction_std']=predictions.std(0).tolist();np.save(directory/f'selection_step_{step:04d}.npy',predictions);model.train()
            history.append(record);write_json(directory/'history.json',history);print(json.dumps(record),flush=True)
            publish('recovery',step)
            if not args.production and seen==len(fit):publish('best',step,record['selection']['rmse'])
            write_json(directory/'disk_usage.json',store.usage());write_json(directory/'reload_checks.json',reload_checks)
            sync_run(directory) # Verified quota-checked Drive persistence before the next training window.
    if args.production:
        if 'final' not in state()['production']:publish('production',steps)
        token=state()['production']['final'];selected_step=steps
    else:
        selected=state()['best']
        if not selected:raise RuntimeError('No full-coverage checkpoint eligible for selection')
        token=selected['object'];selected_step=json.loads((object_path(token)/'manifest.json').read_text())['metadata']['step']
    selected_path=object_path(token)/'inference';selected_metric=None if args.production else state()['best']['metric']
    result=dict(run=name,dataset=args.dataset,variant=args.variant,seed=args.seed,production=args.production,
                steps=steps,selected_step=selected_step,selected_checkpoint=str(selected_path.relative_to(ROOT)),
                checkpoint=str(selected_path.relative_to(ROOT)),selected_selection_rmse=selected_metric,
                unique_fit_examples_seen=len(set(order)),fit_n=len(fit),full_fit_coverage=True,
                seconds=elapsed(),peak_device_bytes=peak_memory,max_gradient_norm=max_norm,
                gradients_finite=True,reload_checks=reload_checks,history=history,
                assessment_used=False,exact_resume_retired_after_completion=True)
    assert result['unique_fit_examples_seen']==len(fit)
    write_json(directory/'completion_draft.json',result)
    store.finish(keep_recovery=False)
    result['disk_usage']=store.usage();write_json(directory/'disk_usage.json',result['disk_usage']);write_json(directory/'reload_checks.json',reload_checks);write_json(directory/'completion.json',result)
    sync_run(directory)
    print('COMPLETE',json.dumps(result),flush=True)

if __name__=='__main__':main()
