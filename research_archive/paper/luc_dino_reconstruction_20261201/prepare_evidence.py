from pathlib import Path
from datetime import datetime
from copy import deepcopy
from zipfile import ZipFile
import json, hashlib, shutil, re
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, confusion_matrix
from docx import Document

R=Path(__file__).resolve().parent; P=R.parent
OLD=P/'tr20_reconstruction_20261201'; M=P/'dinov3_update_mechanism_20261201'; F=P/'dinov3_frozen_routes_20261201'
SOURCE=OLD/'Gradient-Free Few-Shot Φ-OTDR Event Recognition via Dual-View Subspace Modelling_TR20_20261201_1730.docx'
TITLE='Gradient-Free Few-Shot Φ-OTDR Event Recognition via Late-Block Update Correction and Dual-View Subspace Modelling'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(n,x):(R/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def metric(y,p):return dict(f1=100*f1_score(y,p,average='macro'),accuracy=100*accuracy_score(y,p),ba=100*balanced_accuracy_score(y,p))
def holm(p):
    p=np.asarray(p); ix=np.argsort(p); out=np.empty(len(p)); out[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p))))); return out
def paired(a,b):
    d=np.asarray(a)-np.asarray(b); se=stats.sem(d); margin=stats.t.ppf(.975,len(d)-1)*se
    return dict(gain=d.mean(),ci_low=d.mean()-margin,ci_high=d.mean()+margin,p_t=stats.ttest_1samp(d,0).pvalue,positive=int((d>0).sum()))
def main():
    for s in ['backup_previous','figures','reports','source_assets','review','rendered_main','rendered_supplement']:(R/s).mkdir(exist_ok=True)
    files=list(OLD.glob('*.docx'))+list(OLD.glob('*.py'))+[OLD/'project_context.md',OLD/'protocol.json']
    files += [M/x for x in ['run_study.py','protocol.json','protocol.md','selection_lock.json','verification.json','audit_controls.py','verify_report.py']]
    manifest=[]
    for p in files:
        dest=R/'backup_previous'/p.parent.name/p.name;dest.parent.mkdir(exist_ok=True)
        if not dest.exists():shutil.copy2(p,dest)
        assert sha(p)==sha(dest)
        manifest.append(dict(source=str(p),backup=str(dest),sha256=sha(p)))
    dump('backup_manifest.json',manifest)
    doc=Document(SOURCE)
    dump('source_structure.json',[dict(i=i,style=p.style.name,text=p.text,math=bool(p._p.xpath('.//m:oMath')),image=bool(p._p.xpath('.//a:blip'))) for i,p in enumerate(doc.paragraphs)])
    for num in [2,3,4]:
        pi=next(i for i,p in enumerate(doc.paragraphs) if p.text.startswith(f'Figure {num}.'))
        img=next(p for p in reversed(doc.paragraphs[:pi]) if p._p.xpath('.//a:blip'))
        rid=img._p.xpath('.//a:blip')[0].get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')
        part=doc.part.related_parts[rid]; (R/'source_assets'/f'figure{num:02d}{Path(part.partname).suffix}').write_bytes(part.blob)
    raw=pd.read_csv(M/'reports/verified_raw.csv'); raw=raw[raw.method!='tr'].copy()
    random_mean=raw[raw.method.isin(['random0','random1','random2'])].groupby(['split','seed','K'],as_index=False)[['f1','accuracy','ba']].mean()
    random_mean['method']='random_mean';raw=pd.concat([raw,random_mean],ignore_index=True)
    raw.to_csv(R/'reports/mechanism_raw.csv',index=False)
    ps=pd.read_csv(M/'reports/paired_statistics.csv'); ps=ps[ps.reference!='tr'];ps.to_csv(R/'reports/mechanism_paired.csv',index=False)
    base=pd.read_csv(OLD/'reports/closed_raw.csv'); names=['1D-CNN','CNN-LSTM','MiniROCKET','SimpleShot-adapted','SubspaceAD-style']
    base=base[base.method.isin(names)&base.shot.isin([1,4,16])].rename(columns={'shot':'K','macro_f1':'f1','balanced_accuracy':'ba'})
    base[['f1','accuracy','ba']]*=100
    aligned=R/'aligned_baselines/raw.csv'
    assert aligned.exists(), 'Aligned DINOv3 visual baseline results are required; no fallback to older backbone.'
    base=pd.concat([base[~base.method.isin(['SimpleShot-adapted','SubspaceAD-style'])],pd.read_csv(aligned)],ignore_index=True)
    own=raw[raw.method=='common_09_12'].copy(); own['method']='LUC-DINO'
    closed=pd.concat([base,own],ignore_index=True); closed.to_csv(R/'reports/closed_raw.csv',index=False)
    closed.groupby(['split','method','K'])[['f1','accuracy','ba']].agg(['mean','std']).to_csv(R/'reports/closed_summary.csv')
    rows=[]
    for split in ['validation','test']:
        local=[]
        for k in [1,4,16]:
            a=own[(own.split==split)&(own.K==k)].sort_values('seed').f1
            for n in names:
                z=base[(base.split==split)&(base.K==k)&(base.method==n)].sort_values('seed').f1
                assert len(a)==len(z)==20
                local.append(dict(split=split,K=k,reference=n,**paired(a.to_numpy(),z.to_numpy())))
        adj=holm([x['p_t'] for x in local])
        for x,p in zip(local,adj):x['p_t_holm']=p
        rows+=local
    pd.DataFrame(rows).to_csv(R/'reports/baseline_paired.csv',index=False)
    views=[]; cm={}; audit=[]
    for split in ['validation','test']:
        arrays=[np.load(F/'scores'/f'update25_l4_{split}_{v}_20.npz') for v in ['log_stft','reshape64']]
        y=arrays[0]['query_labels'];assert np.array_equal(y,arrays[1]['query_labels'])
        for label,w in [('STFT',1.),('Reshape',0.),('Equal fusion',.5),('LUC-DINO',2/3)]:
            # Preserve archived arithmetic order for 2:1.
            sc=(2*arrays[0]['scores']+arrays[1]['scores'])/3 if label=='LUC-DINO' else w*arrays[0]['scores']+(1-w)*arrays[1]['scores']
            pred=sc.argmin(-1)
            for seed in range(20):
                for j,k in enumerate([1,4,16]):
                    rec=dict(split=split,method=label,seed=seed,K=k,**metric(y,pred[seed,j]));views.append(rec)
                    if label=='LUC-DINO':
                        ref=own[(own.split==split)&(own.seed==seed)&(own.K==k)].iloc[0]
                        assert max(abs(rec[t]-ref[t]) for t in ['f1','accuracy','ba'])<1e-10
            if label=='LUC-DINO':
                for j,k in enumerate([1,4,16]): cm[f'{split}_{k}']=sum(confusion_matrix(y,pred[s,j],labels=np.arange(6)) for s in range(20))
                audit.append(dict(split=split,query_records=len(y),prediction_checks=int(pred.size)))
        for z in arrays:z.close()
    view=pd.DataFrame(views); view.to_csv(R/'reports/views_raw.csv',index=False)
    view.groupby(['split','method','K'])[['f1','accuracy','ba']].agg(['mean','std']).to_csv(R/'reports/views_summary.csv')
    vp=[]
    for split in ['validation','test']:
        local=[]
        for k in [1,4,16]:
            a=view[(view.split==split)&(view.method=='LUC-DINO')&(view.K==k)].sort_values('seed').f1.to_numpy()
            for name in ['STFT','Reshape','Equal fusion']:
                z=view[(view.split==split)&(view.method==name)&(view.K==k)].sort_values('seed').f1.to_numpy()
                local.append(dict(split=split,K=k,reference=name,**paired(a,z)))
        for x,p in zip(local,holm([x['p_t'] for x in local])):x['p_t_holm']=p
        vp+=local
    pd.DataFrame(vp).to_csv(R/'reports/views_paired.csv',index=False);np.savez_compressed(R/'reports/confusions.npz',**cm)
    cls=pd.read_csv(M/'reports/per_class.csv');cls=cls[cls.method=='common_09_12'];cls.to_csv(R/'reports/per_class.csv',index=False)
    dump('verification.json',dict(primary_predictions_recomputed=audit,neural_training=False,source_hash=sha(SOURCE),prior_verification=json.loads((M/'verification.json').read_text()),aligned_visual_baselines=aligned.exists(),scope='View-score reaggregation, native DINOv3 visual readouts, paired analysis; waveform baselines unchanged'))
    print(closed[closed.split=='test'].groupby(['method','K']).f1.agg(['mean','std']).to_string())
    print(view[(view.split=='test')&(view.K==16)].groupby('method').f1.agg(['mean','std']).to_string())
if __name__=='__main__':main()
