import numpy as np

def score(gold,pred):
 pred=np.round(np.clip(pred,1,9),2);e=(pred-np.asarray(gold))**2
 return dict(rmse=float(np.sqrt(e.sum(1).mean())),valence_rmse=float(np.sqrt(e[:,0].mean())),arousal_rmse=float(np.sqrt(e[:,1].mean())))

def paired(data,new,base):
 y=np.array([r['target'] for r in data]);groups=sorted({r['group'] for r in data});lookup={g:i for i,g in enumerate(groups)};err=np.zeros((len(groups),2,2));count=np.zeros(len(groups))
 for i,r in enumerate(data):
  g=lookup[r['group']];count[g]+=1;err[g,0]+=(np.round(np.clip(new[i],1,9),2)-y[i])**2;err[g,1]+=(np.round(np.clip(base[i],1,9),2)-y[i])**2
 rng=np.random.default_rng(2026);d=[];coords=[]
 for _ in range(20):
  w=rng.poisson(1,(100,len(groups)));den=w@count;v=np.einsum('bg,gmc->bmc',w,err)/den[:,None,None];d.extend(np.sqrt(v.sum(2))[:,0]-np.sqrt(v.sum(2))[:,1]);coords.extend(np.sqrt(v)[:,0]-np.sqrt(v)[:,1])
 return dict(delta=score(y,new)['rmse']-score(y,base)['rmse'],ci95=np.quantile(d,[.025,.975]).tolist(),coordinate_ci95=np.quantile(coords,[.025,.975],axis=0).tolist(),groups=len(groups),conditional_on_fitted_models=True)
