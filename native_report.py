"""Render saved evidence only; no training, calibration, or new model selection."""
import json
from common import OUT,dump

def main():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 OUT.mkdir(parents=True,exist_ok=True);runs=[]
 for path in sorted((OUT/'runs').glob('*/history.json')):
  history=json.loads(path.read_text());completion=path.with_name('completion.json')
  runs.append({'run':path.parent.name,'history':history,'completion':json.loads(completion.read_text()) if completion.exists() else {'status':'incomplete'}})
 fig,axes=plt.subplots(1,2,figsize=(12,4))
 for r in runs:
  h=r['history'];axes[0].plot([x['step'] for x in h],[x['training_loss'] for x in h],label=r['run'])
  valid=[x for x in h if 'selection' in x]
  if valid:axes[1].plot([x['step'] for x in valid],[x['selection']['rmse'] for x in valid],label=r['run'])
 for ax,label in zip(axes,['Training loss','Selection joint RMSE']):
  ax.set(xlabel='Optimizer updates',ylabel=label);ax.grid(alpha=.2)
  if runs:ax.legend(fontsize=6)
 if not runs:axes[0].text(.1,.5,'No CUDA experiments executed yet',transform=axes[0].transAxes)
 fig.tight_layout();fig.savefig(OUT/'native_learning_curves.png',dpi=160);plt.close(fig)
 lines=['# Native CUDA execution evidence','', 'New namespace; public pretrained initialization. Candidate8 remains the immutable baseline.','']
 lines+=['| Run | Step | Training loss | Selection joint RMSE | V RMSE | A RMSE |','|---|---:|---:|---:|---:|---:|']
 for r in runs:
  for h in r['history']:
   m=h.get('selection',{});lines.append(f"| {r['run']} | {h['step']} | {h['training_loss']:.6f} | {m.get('rmse','—')} | {m.get('valence_rmse','—')} | {m.get('arousal_rmse','—')} |")
 if not runs:lines+=['','No new CUDA training results are available.']
 comparisons={}
 for p in sorted((OUT/'evaluations').glob('*/assessment.json')):comparisons[p.parent.name]=json.loads(p.read_text())
 lines+=['','## Matched comparisons','', 'These use the existing previously studied Phase9 grouped split. Intervals are conditional on fitted models, not an untouched external holdout or a leaderboard estimate.','', '```json',json.dumps(comparisons,indent=2),'```']
 (OUT/'native_report.md').write_text('\n'.join(lines)+'\n');dump(OUT/'native_results_summary.json',{'runs':runs,'comparisons':comparisons});print('Report imports actual saved results; no experiments rerun.')
if __name__=='__main__':main()
