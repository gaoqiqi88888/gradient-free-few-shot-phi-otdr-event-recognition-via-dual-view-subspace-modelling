from pathlib import Path
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import importlib.util,json,time,hashlib,sys
import numpy as np
import torch
R=Path(__file__).resolve().parent;P=R.parent
def module(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
a=module('temporal_source',P/'otdr_time_attention_20261130_1513/run_attention.py')
c=module('components_source',P/'scope_mechanism_20261127_1836/compute_components.py')
KS=[1,2,4,8,16];SEEDS=list(range(20));METHODS=['time_100','grid_100','shuffle_100']
OLD=a.R
def dump(name,obj): (R/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def getter(part,view,method):
    root=R if part=='support' else OLD
    ids=np.load(root/'features'/part/'indices.npy');idx={int(v):i for i,v in enumerate(ids)}
    data=np.load(root/'features'/part/f'{view}_{method}.npy',mmap_mode='r')
    return lambda ids:np.asarray(data[[idx[int(i)] for i in ids]])
@torch.inference_mode()
def compute():
    start=time.time();scales=[]
    for vi,view in enumerate(a.VIEWS):
        for method in METHODS:
            for split in ['validation','test']:
                dest=R/'scores'/f'{split}_{view}_{method}.npz'
                if dest.exists():continue
                ids=a.SPLITS[split];q=torch.from_numpy(getter(split,view,method)(ids).astype(np.float32)).to(a.D)
                get=getter('support',view,method)
                keys=c.KEYS+['center_raw','rank32_raw','rank64_raw'] if method=='time_100' else ['pca_raw']
                out={key:np.empty((20,5,len(ids),6),np.float32) for key in keys}
                for seed in SEEDS:
                    for ki,k in enumerate(KS):
                        si=a.old.support_ids(seed,k);sx=torch.from_numpy(get(si).astype(np.float32)).to(a.D)
                        for cls in range(6):
                            s=sx[a.Y[si]==cls].reshape(-1,384)
                            torch.manual_seed(61000+vi*10000+seed*100+ki*10+cls)
                            mu=s.mean(0);z=s-mu
                            _,sv,u=torch.pca_lowrank(z,q=64,center=False,niter=3)
                            e=sv.square();rank=min(int(torch.searchsorted(e.cumsum(0)/e.sum(),torch.tensor(.99,device=a.D)))+1,64)
                            basis=u[:,:rank];res=(z.square().sum(1)-(z@basis).square().sum(1)).clamp_min(0).sqrt()
                            sr=res.median().clamp_min(1e-4)
                            if method=='time_100':
                                vals,sr,sm,rank=c.score(q,s,(mu,basis,sr))
                                for key in c.KEYS:out[key][seed,ki,:,cls]=vals[key]
                                scales.append(dict(split=split,view=view,seed=seed,shot=k,cls=cls,rank=rank,pca_scale=sr,memory_scale=sm,full_variance_fraction=float(e[:rank].sum()/z.square().sum())))
                                variants={'center_raw':u[:,:0],'rank32_raw':u[:,:32],'rank64_raw':u}
                            else:variants={'pca_raw':basis}
                            for st in range(0,len(q),96):
                                zz=q[st:st+96].reshape(-1,384)-mu;base=zz.square().sum(1)
                                for key,b in variants.items():
                                    d=(base-(zz@b).square().sum(1)).clamp_min(0).sqrt().reshape(-1,144).mean(1)
                                    out[key][seed,ki,st:st+96,cls]=d.cpu().numpy()
                    print('SCORE',view,method,split,seed,round(time.time()-start,1),flush=True)
                assert all(np.isfinite(v).all() for v in out.values())
                np.savez_compressed(dest,query_indices=ids,query_labels=a.Y[ids],shots=KS,seeds=SEEDS,**out)
                dump(f'scales_{split}_{view}_{method}.json',[s for s in scales if s['split']==split and s['view']==view])
                del q,out,sx;torch.cuda.empty_cache()
def main():
    start=time.time()
    for folder in ['geometry','features','scores','reports','predictions']:(R/folder).mkdir(exist_ok=True)
    torch.set_num_threads(6);torch.cuda.set_device(a.D);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
    a.R=R;a.SEEDS=SEEDS;a.KS=KS;a.SUPPORT=np.unique(np.concatenate([a.old.support_ids(s,16) for s in SEEDS]))
    dump('protocol.json',dict(model='TR-DINO',alpha=1,modified_block=11,readout_blocks=[8,9,10,11],fusion='equal',shots=KS,seeds=SEEDS,neural_updates=0,new_trainable_parameters=0,test_historically_inspected=True,earlier_temporal_gate_passed=False,data=a.CFG['data'],support_ids={f'{s}_{k}':a.old.support_ids(s,k).tolist() for s in SEEDS for k in KS},query_feature_source=str(OLD)))
    if not (R/'extraction_support.json').exists():
        banks=a.build_biases();model=a.screen.load_backbone(a.D);before=a.old.tensor_digest(model)
        a.extract('support',METHODS,model,banks)
        assert a.old.tensor_digest(model)==before
        dump('frozen_weights.json',dict(before=before,after=a.old.tensor_digest(model),equal=True))
        del model,banks;torch.cuda.empty_cache()
    compute()
    dump('formal_completion.json',dict(status='complete',seconds=time.time()-start,neural_updates=0,draws=20,shots=KS,gpu=torch.cuda.get_device_name(a.D)))
if __name__=='__main__':main()
