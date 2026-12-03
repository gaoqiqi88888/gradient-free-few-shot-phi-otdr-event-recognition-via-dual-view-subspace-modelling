from pathlib import Path
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json,time,importlib.util,types
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

R=Path(__file__).resolve().parent; P=R.parent
spec=importlib.util.spec_from_file_location('old',P/'dinov2_parameterfree_20261130_1405/run_pilot.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
D=torch.device('cuda:1'); screen=old.screen; VIEWS=old.VIEWS; KS=[1,4,16]; SEEDS=list(range(5))
CFG=old.CONFIG; Y=np.load(CFG['data']['labels']); SPLITS=np.load(CFG['data']['split'])
TRACES=np.load(CFG['data']['traces'],mmap_mode='r')
PREV=P/'dinov2_trainingfree_routes_20261130_1435'
SUPPORT=np.unique(np.concatenate([old.support_ids(s,16) for s in SEEDS]))
METHODS=['native']+[f'{m}_{a}' for a in ['025','100'] for m in ['time','grid','shuffle']]
STATE={'bias':None,'alpha':0.,'calls':0}

def save(name,data):
    (R/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

def resize_membership(n):
    # Each basis vector is a source coordinate; interpolate reproduces the actual resize.
    basis=torch.eye(n,dtype=torch.float64)[:,None,:]
    resized=F.interpolate(basis,size=168,mode='linear',align_corners=False)[:,0]
    return resized.reshape(n,12,14).mean(-1).T.contiguous()

def normalize_bias(distance):
    mask=~torch.eye(144,dtype=torch.bool)
    assert torch.all(distance>=-1e-10)
    return -distance.clamp_min(0)/distance[mask].mean()

def build_biases():
    w=resize_membership(64)
    reshape=torch.einsum('ri,cj->rcij',w,w).reshape(144,4096)
    wt=resize_membership(129)
    frame=torch.zeros(129,4096,dtype=torch.float64)
    hann=torch.hann_window(128,dtype=torch.float64).square();hann/=hann.sum()
    for j in range(129):
        idx=torch.arange(128)+j*32-64
        idx=torch.where(idx<0,-idx,idx)
        idx=torch.where(idx>4095,8190-idx,idx)
        frame[j].scatter_add_(0,idx,hann)
    stft=(wt@frame)[None].repeat(12,1,1).reshape(144,4096)
    coords=torch.cartesian_prod(torch.arange(12),torch.arange(12)).double()
    grid=normalize_bias(torch.cdist(coords,coords))
    banks={};checks=[]
    for vi,(view,mass) in enumerate(zip(VIEWS,[stft,reshape])):
        assert torch.allclose(mass.sum(1),torch.ones(144,dtype=torch.float64),atol=1e-12)
        cdf=mass.cumsum(1)
        dist=torch.cdist(cdf,cdf,p=1)
        temporal=normalize_bias(dist)
        perm=np.random.default_rng(20261130+vi).permutation(144)
        shuffled=temporal[perm][:,perm]
        assert torch.equal(torch.sort(temporal.flatten()).values,torch.sort(shuffled.flatten()).values)
        for name,b in [('time',temporal),('grid',grid),('shuffle',shuffled)]:
            full=torch.zeros(145,145,dtype=torch.float32);full[1:,1:]=b.float()
            assert torch.equal(full,full.T) and torch.equal(full.diag(),torch.zeros(145))
            banks[(view,name)]=full.to(D)
        np.savez_compressed(R/'geometry'/f'{view}.npz',mass=mass.numpy(),time_bias=temporal.numpy(),
                            grid_bias=grid.numpy(),shuffle_bias=shuffled.numpy(),permutation=perm)
        checks.append({'view':view,'max_mass_sum_error':float((mass.sum(1)-1).abs().max()),
                       'mean_temporal_distance_samples':float(dist[~torch.eye(144,dtype=torch.bool)].mean()),
                       'shuffle_preserves_entries':True})
    assert torch.equal(stft[:12],stft[12:24])
    save('geometry_checks.json',checks)
    return banks

def modified_attention(self,x,attn_mask=None,is_causal=False):
    assert attn_mask is None and not is_causal and self.gate is None and not self.training
    b,n,c=x.shape
    q,k,v=self.qkv(x).reshape(b,n,3,self.num_heads,self.head_dim).permute(2,0,3,1,4).unbind(0)
    q,k=self.q_norm(q),self.k_norm(k)
    mask=None if STATE['alpha']==0 else (STATE['bias']*STATE['alpha']).to(q.dtype)
    h=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
    h=self.norm(h.transpose(1,2).reshape(b,n,self.attn_dim))
    STATE['calls']+=1
    return self.proj_drop(self.proj(h))

@torch.inference_mode()
def extract(part,methods,model,banks):
    dest=R/'features'/part;dest.mkdir(exist_ok=True)
    ids=SUPPORT if part=='support' else SPLITS[part]
    np.save(dest/'indices.npy',ids)
    attn=model.blocks[11].attn;native=attn.forward
    captured={}
    hook=model.blocks[11].register_forward_pre_hook(lambda mod,args:captured.update(x=args[0]))
    checks=[];started=time.time()
    for view in VIEWS:
        arrays={m:np.lib.format.open_memmap(dest/f'{view}_{m}.npy',mode='w+',dtype=np.float16,
                                           shape=(len(ids),144,384)) for m in methods}
        for start in range(0,len(ids),24):
            batch=ids[start:start+24];images=screen.make_images(TRACES[batch],view,168,D)
            attn.forward=native
            with torch.autocast('cuda',dtype=torch.float16):
                layers=model.get_intermediate_layers(images,n=[8,9,10,11])
                final_input=captured['x']
                baseline=F.normalize(torch.stack(layers).mean(0).float(),dim=-1)
                if start==0:
                    STATE['alpha']=0.;attn.forward=types.MethodType(modified_attention,attn)
                    identity=model.blocks[11](final_input)[:,1:]
                    err=float((identity-layers[-1]).abs().max());assert err<1e-5,err
                    historical=old.original_getter(view)(batch)
                    cache_err=float(np.abs(baseline.cpu().half().numpy().astype(np.float32)-historical.astype(np.float32)).max())
                    assert cache_err<.002,cache_err
                    checks.append({'view':view,'zero_bias_block_error':err,'historical_feature_error':cache_err})
                for method in methods:
                    if method=='native':out=baseline
                    else:
                        family,strength=method.split('_');STATE.update(bias=banks[(view,family)],alpha={'025':.25,'100':1.}[strength])
                        attn.forward=types.MethodType(modified_attention,attn)
                        final=model.blocks[11](final_input)[:,1:]
                        out=F.normalize(torch.stack([*layers[:3],final]).mean(0).float(),dim=-1)
                        if start==0:
                            direct=model.get_intermediate_layers(images,n=[8,9,10,11])
                            reference=F.normalize(torch.stack(direct).mean(0).float(),dim=-1)
                            error=float((out-reference).abs().max());assert error<1e-6,error
                            checks.append({'view':view,'method':method,'cached_prefix_vs_full_forward_error':error,
                                           'change_from_native':float((out-baseline).abs().max())})
                    array=out.cpu().half().numpy();assert np.isfinite(array).all()
                    arrays[method][start:start+len(batch)]=array
            if start%1200==0:print('EXTRACT',part,view,min(start+24,len(ids)),len(ids),round(time.time()-started,1),flush=True)
        for array in arrays.values():array.flush()
    hook.remove();attn.forward=native
    save(f'extraction_{part}.json',{'samples':len(ids),'methods':methods,'checks':checks,'seconds':time.time()-started})

def getter(part,view,method):
    ids=np.load(R/'features'/part/'indices.npy');lookup={int(v):i for i,v in enumerate(ids)}
    mm=np.load(R/'features'/part/f'{view}_{method}.npy',mmap_mode='r')
    return lambda ix:np.asarray(mm[[lookup[int(i)] for i in ix]])

def cached_scores(split,view,method):
    if method=='original':
        with np.load(old.BASE/'scores'/f'{split}_{view}.npz') as z:
            assert np.array_equal(z['query_indices'],SPLITS[split])
            return z['pca_raw'][:5,[0,2,4]].copy()
    with np.load(PREV/'scores'/f'{split}_followup20_{view}_layer_scores.npz') as z:
        assert np.array_equal(z['query_indices'],SPLITS[split]) and np.array_equal(z['shots'],KS)
        return z['scores'][:5].copy()

@torch.inference_mode()
def evaluate(split,methods):
    all_scores={};ranks=[];started=time.time()
    for vi,view in enumerate(VIEWS):
        for method in methods:
            if method in ['original','layer_scores']:scores=cached_scores(split,view,method)
            else:
                q=torch.from_numpy(getter(split,view,method)(SPLITS[split]).astype(np.float32)).to(D)
                get=getter('support',view,method)
                scores=np.empty((5,3,len(q),6),np.float32)
                for seed in SEEDS:
                    for ki,k in enumerate(KS):
                        ids=old.support_ids(seed,k);x=torch.from_numpy(get(ids).astype(np.float32)).to(D)
                        for c in range(6):
                            samples=x[Y[ids]==c].reshape(-1,384);mu=samples.mean(0);z=samples-mu
                            torch.manual_seed(61000+vi*10000+seed*100+[1,2,4,8,16].index(k)*10+c)
                            _,sv,u=torch.pca_lowrank(z,q=64,center=False,niter=3)
                            e=sv.square();rank=min(int(torch.searchsorted(e.cumsum(0)/e.sum(),torch.tensor(.99,device=D)))+1,64)
                            u=u[:,:rank];ranks.append({'view':view,'method':method,'seed':seed,'shot':k,'class':c,'rank':rank})
                            for start in range(0,len(q),96):
                                zz=q[start:start+96].reshape(-1,384)-mu
                                d=(zz.square().sum(1)-(zz@u).square().sum(1)).clamp_min(0).sqrt().reshape(-1,144).mean(1)
                                scores[seed,ki,start:start+96,c]=d.cpu().numpy()
                del q,x
            assert np.isfinite(scores).all()
            all_scores[(view,method)]=scores
            np.savez_compressed(R/'scores'/f'{split}_{view}_{method}.npz',scores=scores,query_indices=SPLITS[split],shots=KS,seeds=SEEDS)
            print('SCORE',split,view,method,round(time.time()-started,1),flush=True)
    rows=[];preds={};y=Y[SPLITS[split]]
    for method in methods:
        a,b=[all_scores[(v,method)] for v in VIEWS];pred=((a+b+a)/3).argmin(-1).astype(np.int8)
        preds[method]=pred
        for seed in SEEDS:
            for ki,k in enumerate(KS):rows.append({'split':split,'method':method,'seed':seed,'shot':k,**old.metrics(y,pred[seed,ki])})
    np.savez_compressed(R/'predictions'/f'{split}.npz',query_indices=SPLITS[split],query_labels=y,seeds=SEEDS,shots=KS,**preds)
    df=pd.DataFrame(rows);df.to_csv(R/'reports'/f'{split}_raw.csv',index=False)
    summary=df.groupby(['method','shot'])[['macro_f1','accuracy','balanced_accuracy']].agg(['mean','std']).reset_index()
    summary.columns=['_'.join(c).rstrip('_').replace('_std','_sd') for c in summary.columns]
    summary.to_csv(R/'reports'/f'{split}_summary.csv',index=False)
    pd.DataFrame(ranks).to_csv(R/'reports'/f'{split}_ranks.csv',index=False)
    print(summary[['method','shot','macro_f1_mean','macro_f1_sd']].to_string(index=False),flush=True)
    return df

def selection(df):
    mean=lambda m,k:float(df[(df.method==m)&(df.shot==k)].macro_f1.mean())
    alpha=sorted(['025','100'],key=lambda a:(-mean('time_'+a,16),a))[0]
    m='time_'+alpha
    gains={str(k):100*(mean(m,k)-mean('native',k)) for k in KS}
    val=lambda name:df[(df.method==name)&(df.shot==16)].sort_values('seed').macro_f1.to_numpy()
    positive=int((val(m)>val('native')).sum())
    beats=all(mean(m,16)>mean(f'{c}_{alpha}',16) for c in ['grid','shuffle'])
    gate=gains['16']>=.2 and positive>=4 and gains['1']>=-.5 and gains['4']>=-.5 and beats
    lock={'selected_alpha':alpha,'test_methods':['original','native','layer_scores']+[f'{m}_{alpha}' for m in ['time','grid','shuffle']],
          'validation_gains_pp':gains,'k16_positive_draws':positive,'beats_matched_controls':beats,'validation_gate':gate,
          'validation_sha256':old.sha(R/'reports/validation_raw.csv'),'lock_time_unix':time.time(),'test_started':False}
    save('selection_lock.json',lock);print('LOCK',json.dumps(lock),flush=True)
    return lock

def main():
    started=time.time()
    assert not (R/'completion.json').exists(),'Existing completed run; do not overwrite.'
    for f in ['features','geometry','scores','predictions','reports']:(R/f).mkdir(exist_ok=True)
    torch.set_num_threads(6);torch.cuda.set_device(D);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
    for a,b in [('train','validation'),('train','test'),('validation','test')]:assert not np.intersect1d(SPLITS[a],SPLITS[b]).size
    for seed in SEEDS:
        for k in KS:
            ids=old.support_ids(seed,k)
            assert len(np.unique(ids))==6*k and np.isin(ids,SPLITS['train']).all()
            assert np.array_equal(np.bincount(Y[ids],minlength=6),np.full(6,k))
    sources=[Path(__file__),R/'protocol.md',Path(old.__file__),Path(screen.__file__),screen.WEIGHT_PATH,old.EXTRA/'protocol.json']
    hashes={str(p):old.sha(p) for p in sources};save('source_hashes.json',hashes)
    save('protocol.json',{'data':CFG['data'],'shots':KS,'seeds':SEEDS,'support_ids':{f'{s}_{k}':old.support_ids(s,k).tolist() for s in SEEDS for k in KS},
                          'methods':METHODS,'neural_updates':0,'new_trainable_parameters':0,'test_historically_used':True})
    banks=build_biases();model=screen.load_backbone(D);digest=old.tensor_digest(model)
    assert all(not p.requires_grad for p in model.parameters())
    extract('support',METHODS,model,banks)
    extract('validation',METHODS,model,banks)
    val=evaluate('validation',['original','layer_scores']+METHODS)
    lock=selection(val)
    extract('test',[m for m in lock['test_methods'] if m not in ['original','layer_scores']],model,banks)
    test=evaluate('test',lock['test_methods'])
    assert old.tensor_digest(model)==digest
    assert all(old.sha(p)==h for p,h in hashes.items())
    save('completion.json',{'status':'complete','validation_evaluations':len(val),'test_evaluations':len(test),
                           'neural_updates':0,'new_trainable_parameters':0,'model_hash_before':digest,'model_hash_after':old.tensor_digest(model),
                           'sources_unchanged':True,'seconds':time.time()-started,'gpu':torch.cuda.get_device_name(D),
                           'attention_calls':STATE['calls'],'torch':torch.__version__})
    print('COMPLETE',round(time.time()-started,1),flush=True)

if __name__=='__main__':main()
