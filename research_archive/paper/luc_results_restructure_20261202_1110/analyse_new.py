from pathlib import Path
import json,hashlib,shutil
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix,f1_score,accuracy_score,precision_recall_fscore_support
R=Path(__file__).resolve().parent;P=R.parent;M=P/'dinov3_update_mechanism_20261201';A=P/'luc_dino_reconstruction_20261201';F=P/'dinov3_frozen_routes_20261201'
O=R/'reports';O.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source=next((P/'luc_design_rationale_20261202_1030').glob('*_1038.docx'))
backup=R/'backup_previous';backup.mkdir(exist_ok=True)
if not (backup/source.name).exists():shutil.copy2(source,backup/source.name)
assert sha(source)==sha(backup/source.name)
def paired(x,y):
    d=np.asarray(x)-np.asarray(y);half=stats.t.ppf(.975,19)*stats.sem(d)
    return dict(gain=d.mean(),ci_low=d.mean()-half,ci_high=d.mean()+half,p=stats.ttest_1samp(d,0).pvalue,positive=int((d>0).sum()))
z=np.load(M/'predictions/common_09_12_test.npz');n=np.load(M/'predictions/native_test.npz')
assert np.array_equal(z['query_indices'],n['query_indices'])
y=z['query_labels'];pred=z['predictions'];native=n['predictions'];assert pred.shape==(20,3,5013)
cm={};perclass=[];changes=[];complement=[]
names=['Car','Excavation','Manual tapping','Road breaker','Water','Noise']
sv=[np.load(F/'scores'/f'update25_l4_test_{v}_20.npz')['scores'] for v in ['log_stft','reshape64']]
assert np.array_equal(((2*sv[0]+sv[1])/3).argmin(-1),pred)
for j,k in enumerate([1,4,16]):
    cms=[]
    for seed in range(20):
        pr=pred[seed,j];pn=native[seed,j];c=confusion_matrix(y,pr,labels=range(6));cms.append(c)
        pp,rr,ff,_=precision_recall_fscore_support(y,pr,labels=range(6),zero_division=0)
        for i,name in enumerate(names):perclass.append(dict(seed=seed,K=k,cls=i,name=name,precision=pp[i]*100,recall=rr[i]*100,f1=ff[i]*100))
        corrected=int(((pn!=y)&(pr==y)).sum());spoiled=int(((pn==y)&(pr!=y)).sum())
        assert corrected-spoiled==int((pr==y).sum()-(pn==y).sum())
        changes.append(dict(seed=seed,K=k,corrected=corrected,spoiled=spoiled,net=corrected-spoiled,disagreements=int((pr!=pn).sum())))
        ca=sv[0][seed,j].argmin(-1)==y;cb=sv[1][seed,j].argmin(-1)==y;cf=pr==y
        complement.append(dict(seed=seed,K=k,both_correct=int((ca&cb).sum()),only_stft=int((ca&~cb).sum()),only_reshape=int((~ca&cb).sum()),both_wrong=int((~ca&~cb).sum()),fusion_correct=int(cf.sum()),recovered_from_either_error=int((cf&~(ca&cb)).sum()),lost_from_either_correct=int((~cf&(ca|cb)).sum()),oracle_either_correct=int((ca|cb).sum())))
    cm[f'K{k}']=np.stack(cms);cm[f'row_percent_K{k}']=np.stack(cms)/np.bincount(y)[None,:,None]*100
pc=pd.DataFrame(perclass);pc.to_csv(O/'class_raw.csv',index=False);pc.groupby(['K','cls','name'])[['precision','recall','f1']].agg(['mean','std']).to_csv(O/'class_summary.csv')
pd.DataFrame(changes).to_csv(O/'prediction_changes.csv',index=False);pd.DataFrame(complement).to_csv(O/'view_complementarity.csv',index=False)
np.savez_compressed(O/'confusions.npz',**cm)
strength=pd.read_csv(R/'strength/raw.csv');assert len(strength)==100 and strength.groupby('gamma').seed.nunique().eq(20).all()
comparisons=[]
for g in [0,.125,.5,1.]:comparisons.append(dict(reference_gamma=g,**paired(strength[strength.gamma==.25].sort_values('seed').f1,strength[strength.gamma==g].sort_values('seed').f1)))
df=pd.DataFrame(comparisons);ix=np.argsort(df.p.to_numpy());adj=np.empty(4);adj[ix]=np.minimum(1,np.maximum.accumulate(df.p.to_numpy()[ix]*(4-np.arange(4))));df['p_holm']=adj;df.to_csv(O/'strength_paired.csv',index=False)
evidence=dict(source=str(source),source_sha256=sha(source),new_analysis='Per-query reanalysis of all 20 matched draws; no new recognition fitting for class/confusion analyses',class_mean=pc.groupby(['K','name'])[['f1','recall']].mean().reset_index().to_dict('records'),prediction_changes=pd.DataFrame(changes).groupby('K').mean().reset_index().to_dict('records'),complementarity=pd.DataFrame(complement).groupby('K').mean().reset_index().to_dict('records'),strength=strength.groupby('gamma').f1.agg(['mean','std']).reset_index().to_dict('records'),strength_pairs=df.to_dict('records'))
(O/'evidence.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
print(pc.groupby(['K','name']).f1.mean().to_string());print(pd.DataFrame(changes).groupby('K').mean().to_string());print(df.to_string(index=False))
for k in [1,16]:
    c=cm[f'row_percent_K{k}'].mean(0);np.fill_diagonal(c,0);inds=np.dstack(np.unravel_index(np.argsort(c.ravel())[-5:][::-1],c.shape))[0]
    print('TOP CONFUSIONS',k,[(names[i],names[j],float(c[i,j])) for i,j in inds])
