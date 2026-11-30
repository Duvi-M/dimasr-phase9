"""Executed by the user in Colab; inference-only CUDA environment gate."""
import gc,json,time
from common import ROOT,OUT,sha,dump,config
from colab_runtime import require_cuda,code_hashes

def main():
 import numpy as np,torch,transformers
 from phase9_protocol import verify_groups,rows
 from phase9_model import Model,get_tokenizer,predict
 require_cuda();verify_groups()
 assert torch.__version__.split('+')[0]=='2.11.0' and transformers.__version__=='5.8.0'
 assert (OUT/'data_download_verification.json').exists() and (OUT/'pretrained_provenance.json').exists()
 for e in config('models.json').values():
  for n,info in e['files'].items():assert sha(ROOT/e['directory']/n)==info['sha256']
 cases=[{k:v for k,v in r.items() if k not in ['opinion','target']} for r in rows('fit','rus_restaurant')[:2]];checks={}
 for variant in ['xlmr_control','opinion']:
  torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
  tok=get_tokenizer(variant);m=Model(variant).to('cuda');p=predict(m,cases,tok,'cuda');assert p.shape==(2,2) and np.isfinite(p).all()
  if variant=='opinion':assert ((p>=1)&(p<=9)).all()
  checks[variant]={'finite_forward':True,'input_only_inference':True,'optimizer_steps':0};del m;gc.collect();torch.cuda.empty_cache()
 result={'time_unix':time.time(),'gpu':torch.cuda.get_device_name(0),'vram_bytes':torch.cuda.get_device_properties(0).total_memory,'torch':torch.__version__,'cuda':torch.version.cuda,'source_sha256':code_hashes(),'checks':checks,'training_started':False}
 dump(OUT/'environment_verified.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
