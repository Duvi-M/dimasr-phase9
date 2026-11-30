"""Bounded mDeBERTa pair regression; optional opinion head is supervision only."""
from pathlib import Path
import sys,json,re,os
ROOT=Path(os.environ.get('DIMASR_PROJECT_ROOT',Path(__file__).resolve().parent)).resolve()
OUT=ROOT/'outputs/phase9_cuda_native_v1'
VENDOR=OUT/'vendor'
# macOS vendor wheels are intentionally excluded; use pinned Linux environment.
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer
REVISION='a0484667b22365f84929a935b5e50a51f71f159d'
MODEL_ID='microsoft/mdeberta-v3-base'
def get_tokenizer(variant='plain',checkpoint=None):
 if isinstance(variant,Path) or str(variant) not in ['plain','control','opinion','xlmr_control']:
  source=Path(variant)
 elif checkpoint is not None:
  source=Path(checkpoint)
  if (source/'tokenizer').is_dir():source=source/'tokenizer'
 else:source=ROOT/'outputs/pretrained' if variant=='xlmr_control' else OUT/'pretrained'
 tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True,use_fast=True)
 # Transformers5.8's automatic SP converter uses NFC, whereas this checkpoint's
 # original SP model specifies a compiled nmt_nfkc normalizer. Preserve its map.
 if (source/'spm.model').exists() and not (source/'tokenizer.json').exists():
  from sentencepiece import sentencepiece_model_pb2
  from tokenizers import normalizers,Regex
  proto=sentencepiece_model_pb2.ModelProto();proto.ParseFromString((source/'spm.model').read_bytes())
  tokenizer.backend_tokenizer.normalizer=normalizers.Sequence([normalizers.Precompiled(proto.normalizer_spec.precompiled_charsmap),normalizers.Replace(Regex(r'\s+'),' '),normalizers.Strip()])
 return tokenizer
class Model(torch.nn.Module):
 def __init__(self,variant='plain',source=None):
  super().__init__();assert variant in ['plain','control','opinion','xlmr_control'];self.variant=variant;self.source_revision='e73636d4f797dec63c3081bb6ed5c7b0bb3f2089' if variant=='xlmr_control' else REVISION
  self.encoder=AutoModel.from_pretrained(source or (ROOT/'outputs/pretrained' if variant=='xlmr_control' else OUT/'pretrained'),local_files_only=True,attn_implementation='eager',dtype=torch.float32,**({'add_pooling_layer':False} if variant=='xlmr_control' else {}))
  h=self.encoder.config.hidden_size;self.dropout=torch.nn.Dropout(.1);self.regression=torch.nn.Linear(h if variant=='xlmr_control' else 2*h,2);self.opinion_head=torch.nn.Linear(h,1);self.norm=torch.nn.Identity() if variant=='xlmr_control' else torch.nn.LayerNorm(2*h)
  torch.nn.init.normal_(self.regression.weight,std=.02);torch.nn.init.zeros_(self.regression.bias)
 def forward(self,x,aspect,sentence):
  hidden=self.encoder(**x).last_hidden_state;mask=x['attention_mask'].unsqueeze(-1);pair=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1);asp=(hidden*aspect.unsqueeze(-1)).sum(1)/aspect.sum(1,keepdim=True).clamp_min(1)
  logits=self.regression(self.dropout(self.norm(pair if self.variant=='xlmr_control' else torch.cat([pair,asp],dim=-1))))
  return (logits if self.variant=='xlmr_control' else torch.tanh(logits)),self.opinion_head(hidden).squeeze(-1)
 def save(self,directory,tokenizer):
  directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
  if any(directory.iterdir()):raise FileExistsError('Inference writer requires empty directory')
  self.encoder.save_pretrained(directory/'encoder');tokenizer.save_pretrained(directory/'tokenizer');torch.save({'regression':self.regression.state_dict(),'opinion':self.opinion_head.state_dict(),'norm':self.norm.state_dict()},directory/'heads.pt')
  (directory/'model.json').write_text(json.dumps(dict(variant=self.variant,model='FacebookAI/xlm-roberta-base' if self.variant=='xlmr_control' else MODEL_ID,revision=self.source_revision,architecture='mDeBERTa: pair mask mean +explicit aspect-token mean, LayerNorm, dropout0.1, linear2 tanh bound; XLMR control: unbounded pair mean HeadA; separate optional token opinion head',target='(VA-5)/4',max_length=256),indent=2))
 @classmethod
 def load_model(cls,directory,variant=None,device='cuda'):
  directory=Path(directory);cfg=json.loads((directory/'model.json').read_text());variant=variant or cfg['variant'];assert variant==cfg['variant'];m=cls(variant,directory/'encoder');st=torch.load(directory/'heads.pt',map_location='cpu',weights_only=True);m.regression.load_state_dict(st['regression']);m.opinion_head.load_state_dict(st['opinion']);m.norm.load_state_dict(st['norm']);return m.to(device)
def batch(data,tokenizer,device,supervise=False):
 enc=tokenizer([r['text'] for r in data],[r['aspect'] for r in data],padding='max_length',max_length=256,truncation='only_first',return_offsets_mapping=True,return_tensors='pt');offsets=enc.pop('offset_mapping');seq=[enc.sequence_ids(i) for i in range(len(data))];aspect=torch.tensor([[s==1 for s in ids] for ids in seq],device=device);sentence=torch.tensor([[s==0 for s in ids] for ids in seq],device=device);assert bool((aspect.sum(1)>0).all()) and bool((sentence.sum(1)>0).all()),'Sentence or aspect lost under truncation';labels=torch.full(aspect.shape,-100.,device=device)
 if supervise:
  for i,r in enumerate(data):
   opinion=r.get('opinion','NULL')
   if not opinion or opinion=='NULL':continue
   spans=[m.span() for m in re.finditer(re.escape(opinion),r['text'],re.IGNORECASE)]
   # Only label examples with a fully retained occurrence. Partially truncated spans are not gold targets.
   visible=[(a,b) for (a,b),s in zip(offsets[i].tolist(),seq[i]) if s==0 and b>a]
   complete=[(a,b) for a,b in spans if visible and a>=min(x[0] for x in visible) and b<=max(x[1] for x in visible)]
   positive=[j for j,((a,b),s) in enumerate(zip(offsets[i].tolist(),seq[i])) if s==0 and b>a and any(a<end and b>start for start,end in complete)]
   if positive:labels[i,sentence[i]]=0;labels[i,positive]=1
 target=(torch.tensor([r.get('target',[5,5]) for r in data],dtype=torch.float32,device=device)-5)/4
 return enc.to(device),aspect,sentence,target,labels
def predict(model,data,tokenizer,device='cuda'):
 model.eval();values=[]
 with torch.no_grad():
  for i in range(0,len(data),2):
   x,a,s,_,_=batch(data[i:i+2],tokenizer,device);values.extend((model(x,a,s)[0]*4+5).cpu().tolist())
 return np.asarray(values)
