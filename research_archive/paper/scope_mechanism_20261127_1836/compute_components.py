"""Recompute only frozen-token distances; no backbone or gradient training."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'photonics_crossview_scope_20261116'
FORMAL=ROOT.parent/'otdr_fewshot_formal_20261115'
sys.path.insert(0,str(FORMAL))
import formal_common as common
VIEWS=['log_stft','reshape64','cwt']
SHOTS=[1,2,4,8,16]
SEEDS=list(range(20))
KEYS=['pca_cal','memory_cal','sum_cal','max_cal','max_raw','pca_raw','memory_raw','pca_dominates']

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

@torch.inference_mode()
def score(query,support,pca):
    mu,basis,sr=pca
    sm=common.internal_memory_scale(support)
    sh=support.half()
    parts={k:[] for k in KEYS}
    for start in range(0,len(query),48):
        q=query[start:start+48];flat=q.reshape(-1,384);centered=flat-mu
        r2=centered.square().sum(1)
        if basis.shape[1]:r2=r2-(centered@basis).square().sum(1)
        r=r2.clamp_min(0).sqrt()
        m=(2-2*(flat.half()@sh.T).max(1).values.float()).clamp_min(0).sqrt()
        a=r/sr;b=m/sm
        vals=[a,b,0.5*(a+b),torch.maximum(a,b),torch.maximum(r,m),r,m,(a>b).float()]
        for key,val in zip(KEYS,vals):parts[key].append(val.reshape(len(q),144).mean(1).cpu().numpy())
    return {k:np.concatenate(v) for k,v in parts.items()},float(sr),float(sm),basis.shape[1]

def main():
    start=time.time();torch.set_num_threads(6)
    assert torch.cuda.is_available()
    device=torch.device('cuda:1')
    protocol=json.loads((OLD/'protocol.json').read_text(encoding='utf-8'))
    labels=np.load(protocol['data']['labels']);splits=np.load(protocol['data']['split'])
    orders=protocol['formal']['support_orders'];train=set(splits['train'].tolist())
    assert len(labels)==33415
    for split in ('validation','test'):
        assert not train.intersection(splits[split].tolist())
        assert len(splits[split])==5013
    for seed in SEEDS:
        for c in range(6):
            ids=orders[str(seed)][str(c)];assert len(ids)==16 and len(set(ids))==16
            assert set(ids)<=train and np.all(labels[ids]==c)
    source_files=[OLD/'protocol.json',Path(protocol['data']['labels']),Path(protocol['data']['split'])]
    source_files+=list((OLD/'scores').glob('*_scores20.npz'))
    hashes={str(p):sha(p) for p in source_files}
    (ROOT/'source_manifest.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    regressions=[];scales=[]
    (ROOT/'scores').mkdir(exist_ok=True)
    for vi,view in enumerate(VIEWS):
        ids0=np.load(FORMAL/'features'/f'{view}_indices.npy')
        feat0=np.load(FORMAL/'features'/f'{view}_mid_f16.npy',mmap_mode='r')
        ids1=np.load(OLD/'missing_support_indices.npy')
        feat1=np.load(OLD/'features'/f'{view}_missing_mid_f16.npy',mmap_mode='r')
        lookup0={int(v):i for i,v in enumerate(ids0)};lookup1={int(v):i for i,v in enumerate(ids1)}
        assert not set(lookup0).intersection(lookup1)
        for split in ('validation','test'):
            dest=ROOT/'scores'/f'{split}_{view}.npz'
            if dest.exists():
                print('REUSE',dest.name,flush=True);continue
            qi=splits[split].astype(np.int64)
            query=torch.from_numpy(np.array(feat0[[lookup0[int(i)] for i in qi]],dtype=np.float32)).to(device)
            output={key:np.empty((20,5,len(qi),6),np.float32) for key in KEYS}
            source=np.load(OLD/'scores'/f'{split}_{view}_scores20.npz')
            assert np.array_equal(qi,source['query_indices']) and np.array_equal(labels[qi],source['query_labels'])
            assert np.array_equal(SEEDS,source['seeds']) and np.array_equal(SHOTS,source['shots'])
            baseline={k:source[k] for k in ['scope_mean','memory_mean','calibrated_sum_mean']}
            for seed in SEEDS:
                for ki,k in enumerate(SHOTS):
                    for c in range(6):
                        ids=orders[str(seed)][str(c)][:k]
                        arr=np.stack([feat0[lookup0[i]] if i in lookup0 else feat1[lookup1[i]] for i in ids])
                        support=torch.from_numpy(arr.astype(np.float32)).to(device).reshape(-1,384)
                        torch.manual_seed(61000+vi*10000+seed*100+ki*10+c)
                        pca=common.screen.fit_pca(support,.99,64)
                        result,sr,sm,rank=score(query,support,pca)
                        scales.append({'split':split,'view':view,'seed':seed,'shot':k,'class':c,'pca_scale':sr,'memory_scale':sm,'rank':rank})
                        for key in KEYS:output[key][seed,ki,:,c]=result[key]
                    for new,old in [('max_cal','scope_mean'),('sum_cal','calibrated_sum_mean'),('memory_cal','memory_mean')]:
                        delta=float(np.max(np.abs(output[new][seed,ki]-baseline[old][seed,ki])))
                        assert delta<2e-5,(split,view,seed,k,new,delta)
                        regressions.append({'split':split,'view':view,'seed':seed,'shot':k,'rule':new,'max_abs_error':delta})
                print(f'{split} {view} seed={seed} all K done; elapsed={time.time()-start:.1f}s',flush=True)
            assert all(np.isfinite(v).all() for v in output.values())
            assert np.max(np.abs(output['sum_cal']-(output['pca_cal']+output['memory_cal'])/2))<2e-5
            assert np.min(output['max_cal']-output['sum_cal'])>-2e-5
            np.savez_compressed(dest,query_indices=qi,query_labels=labels[qi],seeds=SEEDS,shots=SHOTS,**output)
            (ROOT/f'{split}_{view}_scales.json').write_text(json.dumps([r for r in scales if r['split']==split and r['view']==view]),encoding='utf-8')
            (ROOT/f'{split}_{view}_regression.json').write_text(json.dumps([r for r in regressions if r['split']==split and r['view']==view]),encoding='utf-8')
            del query,output,source,baseline;torch.cuda.empty_cache()
    assert all(sha(Path(p))==h for p,h in hashes.items())
    receipt={'status':'complete','seconds':time.time()-start,'device':str(device),'gpu':torch.cuda.get_device_name(device),
             'neural_gradient_updates':0,'frozen_feature_reuse':True,'splits':['validation','test'],'support_seeds':20,'shots':SHOTS,
             'source_files_unchanged':True,'max_cache_regression_error':max((r['max_abs_error'] for r in regressions),default=0)}
    (ROOT/'compute_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
