"""Match the five baseline families; visual readouts use native DINOv3 caches.
No neural training/extraction. Select SimpleShot normalisation/view by validation
before reading test scores. Preserve archived waveform baseline predictions.
"""
from pathlib import Path
import os, sys, json, importlib.util, time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.stdout.reconfigure(encoding='utf-8');sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score,accuracy_score,balanced_accuracy_score
R=Path(__file__).resolve().parent; B=R.parent/'dinov2_dinov3_tr20_20261201_1753'
sp=importlib.util.spec_from_file_location('b',B/'run_comparison.py');b=importlib.util.module_from_spec(sp);sp.loader.exec_module(b)
KS=[1,4,16];D=torch.device('cuda:1');torch.set_num_threads(6);b.threadpool_limits(6)
def save(n,x):(R/n).write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def metrics(y,p):return dict(f1=100*f1_score(y,p,average='macro'),accuracy=100*accuracy_score(y,p),ba=100*balanced_accuracy_score(y,p))
@torch.inference_mode()
def main():
    out=R/'aligned_baselines';out.mkdir(exist_ok=True)
    save('aligned_baselines/protocol.json',dict(backbone='native DINOv3-S/16',K=KS,support_seeds=list(range(20)),neural_updates=0,selection='SimpleShot: UN or L2N, STFT or reshape or 2:1 dual; validation mean F1 per K; lexical tie break; locked before test; SubspaceAD-style fixed reshape top2/144 residual mean; source PCA states reused',test_status='Historically development-exposed fixed split'))
    support={v:np.load(B/'features'/f'dinov3_support_{v}.npy',mmap_mode='r') for v in b.VIEWS}
    pooled={v:torch.tensor(np.asarray(z,dtype=np.float32).mean(1),device=D) for v,z in support.items()}
    selected=None; rows=[]
    for part in ['validation','test']:
        y=b.a.Y[b.PARTS[part]]; scores={}; sub=np.empty((20,3,len(y),6),np.float32)
        for v in b.VIEWS:
            q=torch.tensor(np.array(np.load(B/'features'/f'dinov3_{part}_{v}.npy',mmap_mode='r'),dtype=np.float32),device=D)
            qp=q.mean(1)
            for norm in ['UN','L2N']:
                s=pooled[v] if norm=='UN' else F.normalize(pooled[v],dim=-1)
                z=qp if norm=='UN' else F.normalize(qp,dim=-1)
                ss=np.empty((20,3,len(y),6),np.float32)
                for seed in range(20):
                    for j,k in enumerate(KS):
                        ids=b.ids(seed,k); ix=[b.LOOKUP[int(i)] for i in ids]
                        means=torch.stack([s[ix][b.a.Y[ids]==c].mean(0) for c in range(6)])
                        ss[seed,j]=torch.cdist(z,means).cpu().numpy()
                scores[f'{norm}_{v}']=ss
            if v=='reshape64':
                for seed in range(20):
                    for j,k in enumerate(KS):
                        states=torch.load(B/'models'/f'dinov3_{v}_{seed}_{k}.pt',weights_only=True,map_location=D)
                        for c,state in enumerate(states):
                            mu,u=state['mu'],state['u']
                            for st in range(0,len(q),96):
                                z=q[st:st+96].reshape(-1,384)-mu
                                residual=(z.square().sum(1)-(z@u).square().sum(1)).clamp_min(0).sqrt().reshape(-1,144)
                                sub[seed,j,st:st+96,c]=residual.topk(2,dim=1).values.mean(1).cpu().numpy()
                    if seed%5==4:print(part,'SubspaceAD groups',seed+1,flush=True)
            del q;torch.cuda.empty_cache()
        for n in ['UN','L2N']:scores[f'{n}_dual']=(2*scores[f'{n}_log_stft']+scores[f'{n}_reshape64'])/3
        if part=='validation':
            choices=[]
            for method,s in scores.items():
                for j,k in enumerate(KS):
                    vals=[metrics(y,s[seed,j].argmin(-1))['f1'] for seed in range(20)]
                    choices.append(dict(K=k,variant=method,mean_f1=float(np.mean(vals))))
            selected={str(k):sorted([r for r in choices if r['K']==k],key=lambda r:(-r['mean_f1'],r['variant']))[0]['variant'] for k in KS}
            save('aligned_baselines/selection_lock.json',dict(selected=selected,all_validation_candidates=choices,locked_at=time.time(),new_test_scores_read=False))
        simple=np.stack([scores[selected[str(k)]][:,j] for j,k in enumerate(KS)],axis=1)
        for method,sc in [('SimpleShot-adapted',simple),('SubspaceAD-style',sub)]:
            pred=sc.argmin(-1);np.savez_compressed(out/f'{method}_{part}.npz',scores=sc,predictions=pred,query_indices=b.PARTS[part],query_labels=y,shots=KS,seeds=np.arange(20))
            for seed in range(20):
                for j,k in enumerate(KS):rows.append(dict(split=part,method=method,seed=seed,K=k,**metrics(y,pred[seed,j])))
    pd.DataFrame(rows).to_csv(out/'raw.csv',index=False)
    print(pd.DataFrame(rows).query("split=='test'").groupby(['method','K']).f1.agg(['mean','std']).to_string(),flush=True)
    save('aligned_baselines/completion.json',dict(evaluations=len(rows),neural_updates=0))
if __name__=='__main__':main()
