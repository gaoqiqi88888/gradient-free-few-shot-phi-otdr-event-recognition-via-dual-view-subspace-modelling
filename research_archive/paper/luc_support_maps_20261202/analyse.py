from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,accuracy_score,balanced_accuracy_score

R=Path(__file__).resolve().parent;KS=[1,2,4,8,16]
NAMES=['Car','Excavation','Manual tapping','Road breaker','Water','Noise']
rows=[];classes=[];changes=[];example=[];details={}
for split in ['validation','test']:
    a=np.load(R/'scores'/f'{split}_log_stft.npz');b=np.load(R/'scores'/f'{split}_reshape64.npz')
    assert np.array_equal(a['query_indices'],b['query_indices'])
    y=a['query_labels'];score=(2*a['scores']+b['scores'])/3
    pred=score.argmin(-1);idx=np.arange(len(y));true=score[:,:,idx,y]
    other=score.copy();other[:,:,idx,y]=np.inf
    competitor=other.argmin(-1);wrong=other.min(-1);margin=wrong-true
    correct=pred==y
    assert np.all(correct[margin>0]) and np.all(~correct[margin<0])
    balanced=lambda v:np.mean([np.mean(v[y==c]) for c in range(6)])
    for seed in range(20):
        for j,k in enumerate(KS):
            p=pred[seed,j];m=margin[seed,j]
            rows.append(dict(split=split,seed=seed,K=k,f1=100*f1_score(y,p,average='macro'),accuracy=100*accuracy_score(y,p),
                ba=100*balanced_accuracy_score(y,p),margin_balanced=balanced(m),true_residual_balanced=balanced(true[seed,j]),
                wrong_residual_balanced=balanced(wrong[seed,j]),positive_margin_pct=100*(m>0).mean(),ties=int((m==0).sum())))
            for c,name in enumerate(NAMES):
                ix=y==c
                classes.append(dict(split=split,seed=seed,K=k,cls=name,margin=m[ix].mean(),recall=100*(p[ix]==c).mean(),true_residual=true[seed,j,ix].mean(),wrong_residual=wrong[seed,j,ix].mean()))
        for start,end in [(0,4),(0,1),(1,2),(2,3),(3,4)]:
            good0=pred[seed,start]==y;good1=pred[seed,end]==y
            change=margin[seed,end]-margin[seed,start]
            changes.append(dict(split=split,seed=seed,K_from=KS[start],K_to=KS[end],corrected=int((~good0&good1).sum()),
                regressed=int((good0&~good1).sum()),still_wrong=int((~good0&~good1).sum()),always_correct=int((good0&good1).sum()),
                margin_gain_balanced=balanced(change),margin_improved_pct=100*(change>0).mean(),
                true_residual_reduced_pct=100*(true[seed,end]<true[seed,start]).mean()))
    details[split]=dict(queries=len(y),ties=int((margin==0).sum()),
        nondecreasing_margin_all_steps_pct=float(100*(np.diff(margin,axis=1)>=0).all(axis=1).mean()),
        nonincreasing_true_residual_all_steps_pct=float(100*(np.diff(true,axis=1)<=0).all(axis=1).mean()))
    np.savez_compressed(R/'reports'/f'decision_arrays_{split}.npz',scores=score,predictions=pred,true_residual=true,wrong_residual=wrong,margin=margin,
        competitors=competitor,query_indices=a['query_indices'],query_labels=y,shots=KS,seeds=np.arange(20))
    if split=='validation':
        maps=np.load(R/'maps_log_stft.npz')
        for i,pos in enumerate(maps['query_positions']):
            for j,k in enumerate(KS):
                example.append(dict(record_id=int(a['query_indices'][pos]),cls=NAMES[y[pos]],seed=0,K=k,prediction=NAMES[pred[0,j,pos]],
                    competitor=NAMES[competitor[0,j,pos]],margin=float(margin[0,j,pos]),true_residual=float(true[0,j,pos]),wrong_residual=float(wrong[0,j,pos])))
df=pd.DataFrame(rows);df.to_csv(R/'reports/raw.csv',index=False)
metrics=['f1','accuracy','ba','margin_balanced','true_residual_balanced','wrong_residual_balanced']
summary=df.groupby(['split','K'])[metrics].agg(['mean','std']);summary.columns=['_'.join(t) for t in summary.columns];summary.reset_index().to_csv(R/'reports/summary.csv',index=False)
cl=pd.DataFrame(classes);cl.to_csv(R/'reports/class_raw.csv',index=False)
cs=cl.groupby(['split','cls','K'])[['margin','recall','true_residual','wrong_residual']].agg(['mean','std']);cs.columns=['_'.join(t) for t in cs.columns];cs.reset_index().to_csv(R/'reports/class_summary.csv',index=False)
ch=pd.DataFrame(changes);ch.to_csv(R/'reports/transitions_raw.csv',index=False)
ts=ch.groupby(['split','K_from','K_to']).agg({col:['mean','std'] for col in ch.columns if col not in ['split','seed','K_from','K_to']});ts.columns=['_'.join(t) for t in ts.columns];ts.reset_index().to_csv(R/'reports/transitions_summary.csv',index=False)
pd.DataFrame(example).to_csv(R/'reports/examples.csv',index=False)
(R/'reports/trajectory_details.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
print(summary.loc['test'].to_string())
print(pd.DataFrame(example)[['cls','K','prediction','margin','true_residual']].to_string(index=False))
print(json.dumps(details))
