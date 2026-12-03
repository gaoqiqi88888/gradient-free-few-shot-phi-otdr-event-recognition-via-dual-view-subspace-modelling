from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score,accuracy_score
R=Path(__file__).resolve().parent;P=R.parent;O=R/'reports';O.mkdir(exist_ok=True)
KS=[1,4,16];rows=[];provenance=[];preds={}
for enc,folder,prefix,suffix in [('Native',P/'dinov2_dinov3_tr20_20261201_1753/scores','dinov3',''),('LUC',P/'dinov3_frozen_routes_20261201/scores','update25_l4','_20')]:
    arrays=[]
    for view in ['log_stft','reshape64']:
        p=folder/f'{prefix}_test_{view}{suffix}.npz';z=np.load(p)
        provenance.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        if arrays:
            assert np.array_equal(z['query_indices'],ids) and np.array_equal(z['query_labels'],y)
        ids=z['query_indices'];y=z['query_labels'];assert np.array_equal(z['seeds'],np.arange(20))
        arrays.append(z['scores'][:,[list(z['shots']).index(k) for k in KS]])
    if enc=='Native':refids=ids.copy();refy=y.copy()
    else:assert np.array_equal(ids,refids) and np.array_equal(y,refy)
    for name,score in [('STFT',arrays[0]),('Reshape',arrays[1]),('Equal',.5*arrays[0]+.5*arrays[1]),('Weighted',(2*arrays[0]+arrays[1])/3)]:
        pred=score.argmin(-1);preds[f'{enc}_{name}']=pred
        for s in range(20):
            for j,k in enumerate(KS):rows.append(dict(encoder=enc,view=name,K=k,seed=s,f1=f1_score(y,pred[s,j],average='macro')*100,accuracy=accuracy_score(y,pred[s,j])*100))
d=pd.DataFrame(rows);d.to_csv(O/'factorial_raw.csv',index=False)
d.groupby(['encoder','view','K'])[['f1','accuracy']].agg(['mean','std']).to_csv(O/'factorial_summary.csv')
old=pd.read_csv(P/'luc_dino_reconstruction_20261201/reports/views_raw.csv');old=old[old.split=='test']
for name,label in [('STFT','STFT'),('Reshape','Reshape'),('Equal','Equal fusion'),('Weighted','LUC-DINO')]:
    a=d[(d.encoder=='LUC')&(d.view==name)].sort_values(['K','seed'])
    b=old[old.method==label].sort_values(['K','seed']);assert np.max(np.abs(a.f1.to_numpy()-b.f1.to_numpy()))<1e-10
for enc,tag in [('Native','native'),('LUC','common_09_12')]:
    z=np.load(P/'dinov3_update_mechanism_20261201/predictions'/f'{tag}_test.npz');assert np.array_equal(preds[f'{enc}_Weighted'],z['predictions'])
def values(enc,view,k):return d[(d.encoder==enc)&(d.view==view)&(d.K==k)].sort_values('seed').f1.to_numpy()
def pair(delta):
    e=stats.t.ppf(.975,19)*stats.sem(delta)
    return dict(gain=delta.mean(),ci_low=delta.mean()-e,ci_high=delta.mean()+e,p=stats.ttest_1samp(delta,0).pvalue,positive=int((delta>0).sum()))
contrasts=[]
for k in KS:
    for view in ['STFT','Reshape','Equal','Weighted']:
        contrasts.append(dict(family='encoder_12',K=k,contrast='LUC minus native',view=view,**pair(values('LUC',view,k)-values('Native',view,k))))
    for view in ['STFT','Reshape','Equal']:
        contrasts.append(dict(family='native_views_9',K=k,contrast='Weighted minus alternative',view=view,**pair(values('Native','Weighted',k)-values('Native',view,k))))
    for view in ['STFT','Reshape']:
        delta=(values('LUC','Weighted',k)-values('LUC',view,k))-(values('Native','Weighted',k)-values('Native',view,k))
        contrasts.append(dict(family='interaction_6',K=k,contrast='Fusion-gain change with LUC',view=view,**pair(delta)))
c=pd.DataFrame(contrasts)
for fam,inds in c.groupby('family').groups.items():
    ps=c.loc[inds,'p'].to_numpy();ix=np.argsort(ps);adj=np.empty(len(ps));adj[ix]=np.minimum(1,np.maximum.accumulate(ps[ix]*(len(ps)-np.arange(len(ps)))))
    c.loc[inds,'p_holm']=adj
c.to_csv(O/'factorial_paired.csv',index=False)
np.savez_compressed(O/'factorial_predictions.npz',**preds,query_indices=ids,query_labels=y,seeds=np.arange(20),shots=KS)
(O/'provenance.json').write_text(json.dumps(dict(sources=provenance,rows=len(d),groups=20,neural_updates=0,new_model_selection=False,scope='Exploratory post-development score reanalysis on existing fixed test; native view combinations newly summarised, no independent acquisition.',families={'encoder_12':12,'native_views_9':9,'interaction_6':6}),indent=2),encoding='utf-8')
print(d[d.K==16].groupby(['encoder','view']).f1.agg(['mean','std']).to_string());print(c[c.K==16].to_string(index=False))
