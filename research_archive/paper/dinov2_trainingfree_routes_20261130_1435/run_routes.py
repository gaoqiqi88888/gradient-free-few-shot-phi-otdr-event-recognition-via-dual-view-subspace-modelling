from pathlib import Path
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys, json, time, hashlib, types, importlib.util
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

R=Path(__file__).resolve().parent
P=R.parent
spec=importlib.util.spec_from_file_location('pilot',P/'dinov2_parameterfree_20261130_1405/run_pilot.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
screen=old.screen;D=torch.device('cuda:1');VIEWS=old.VIEWS;KS=[1,4,16]
METHODS=['original','csa_sum','csa_mean','last_layer','layer_scores','token_fisher','token_shuffle','token_energy']
CFG=old.CONFIG;LABELS=np.load(CFG['data']['labels']);SPLITS=np.load(CFG['data']['split'])
TRACES=np.load(CFG['data']['traces'],mmap_mode='r')
STATE={'mode':'original','calls':0}

def save(name,data):
    (R/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

def attention(self,x,attn_mask=None,is_causal=False):
    assert attn_mask is None and not is_causal and self.gate is None
    b,n,c=x.shape
    q,k,v=self.qkv(x).reshape(b,n,3,self.num_heads,self.head_dim).permute(2,0,3,1,4).unbind(0)
    q,k=self.q_norm(q),self.k_norm(k)
    if STATE['mode']=='identity':
        h=F.scaled_dot_product_attention(q,k,v,dropout_p=0.)
    else:
        assert STATE['mode'] in ['csa_sum','csa_mean']
        h=F.scaled_dot_product_attention(q,q,v,dropout_p=0.)+F.scaled_dot_product_attention(k,k,v,dropout_p=0.)
        if STATE['mode']=='csa_mean':h=h*.5
    h=self.norm(h.transpose(1,2).reshape(b,n,self.attn_dim))
    STATE['calls']+=1
    return self.proj_drop(self.proj(h))

@torch.inference_mode()
def extract(split,kinds):
    dest=R/'features'/split;dest.mkdir(exist_ok=True)
    supports=np.unique(np.concatenate([old.support_ids(s,16) for s in range(20)]))
    ids=np.unique(np.concatenate([supports,SPLITS[split]]))
    np.save(dest/'indices.npy',ids)
    model=screen.load_backbone(D);digest=old.tensor_digest(model)
    assert all(not p.requires_grad for p in model.parameters())
    attn=model.blocks[11].attn;native=attn.forward
    with torch.autocast('cuda',dtype=torch.float16):
        torch.manual_seed(88310);x=torch.randn(2,145,384,device=D)
        reference=native(x);STATE['mode']='identity';identity=attention(attn,x)
        identity_error=float((reference-identity).abs().max())
        assert identity_error<1e-5,identity_error
    checks=[];start_time=time.time()
    for view in VIEWS:
        arrays={kind:np.lib.format.open_memmap(dest/f'{view}_{kind}.npy',mode='w+',dtype=np.float16,shape=(len(ids),144,384)) for kind in kinds}
        for start in range(0,len(ids),24):
            batch=ids[start:start+24];images=screen.make_images(TRACES[batch],view,168,D)
            attn.forward=native
            if any(k.startswith('layer') for k in kinds) or start==0:
                with torch.autocast('cuda',dtype=torch.float16):
                    layers=model.get_intermediate_layers(images,n=[8,9,10,11])
                    original=F.normalize(torch.stack(layers).mean(0).float(),dim=-1)
                if start==0:
                    prior=old.original_getter(view)(batch)
                    err=float(np.abs(original.cpu().half().numpy().astype(np.float32)-prior.astype(np.float32)).max())
                    assert err<.002,(split,view,err)
                    checks.append({'view':view,'max_abs_original_cache_error':err,'samples':len(batch)})
                for j,layer in zip([8,9,10,11],layers):
                    key=f'layer{j}'
                    if key in arrays:arrays[key][start:start+len(batch)]=F.normalize(layer.float(),dim=-1).cpu().half().numpy()
            for mode in ['csa_sum','csa_mean']:
                if mode not in kinds:continue
                STATE['mode']=mode;attn.forward=types.MethodType(attention,attn)
                with torch.autocast('cuda',dtype=torch.float16):
                    layers=model.get_intermediate_layers(images,n=[8,9,10,11])
                    output=F.normalize(torch.stack(layers).mean(0).float(),dim=-1)
                out=output.cpu().half().numpy();assert np.isfinite(out).all()
                arrays[mode][start:start+len(batch)]=out
            if start%2400==0:print('extract',split,view,start+len(batch),'/',len(ids),round(time.time()-start_time,1),flush=True)
        for array in arrays.values():array.flush()
    attn.forward=native
    assert old.tensor_digest(model)==digest
    save(f'extraction_{split}.json',{'kinds':kinds,'samples':len(ids),'checks':checks,'identity_attention_error':identity_error,
         'parameter_digest_before':digest,'parameter_digest_after':old.tensor_digest(model),'new_parameters':0,
         'pretrained_parameters':sum(p.numel() for p in model.parameters()),'seconds':time.time()-start_time})
    del model,arrays;torch.cuda.empty_cache()

def getter(split,view,kind):
    if kind=='original':return old.original_getter(view)
    # Validation files also contain all twenty support draws.
    folder=R/'features'/split
    ids=np.load(folder/'indices.npy');lookup={int(v):i for i,v in enumerate(ids)}
    mm=np.load(folder/f'{view}_{kind}.npy',mmap_mode='r')
    return lambda idx:np.asarray(mm[[lookup[int(i)] for i in idx]])

def normalize_weights(raw):
    raw=raw/(raw.mean().clamp_min(1e-12))
    raw=raw.clamp(.5,2.)
    return raw/raw.sum()

@torch.inference_mode()
def weights(x,ids,view,seed,k):
    uniform=torch.full((144,),1/144,device=D)
    if k==1:return {m:uniform.clone() for m in ['token_fisher','token_shuffle','token_energy']}
    grouped=x.reshape(6,k,144,384)
    mu=grouped.mean(1)
    between=(mu-mu.mean(0,keepdim=True)).square().sum(-1).mean(0)
    within=(grouped-mu[:,None]).square().sum(-1).mean((0,1))
    fisher=normalize_weights(between/(within+1e-6))
    permutation=np.random.default_rng(88100+100*seed+10*VIEWS.index(view)+KS.index(k)).permutation(144)
    images=screen.make_images(TRACES[ids],view,168,D)
    gray=images[:,0]*.229+.485
    energy=F.avg_pool2d((gray[:,None]-.5).square(),14,stride=14).flatten(1).mean(0)
    result={'token_fisher':fisher,'token_shuffle':fisher[torch.as_tensor(permutation,device=D)],'token_energy':normalize_weights(energy)}
    assert all(torch.isfinite(v).all() and abs(float(v.sum())-1)<1e-5 for v in result.values())
    return result

def banks_for(methods):
    kinds=['original']
    for m in methods:
        if m.startswith('csa'):kinds.append(m)
    if 'layer_scores' in methods:kinds += ['layer8','layer9','layer10','layer11']
    elif 'last_layer' in methods:kinds += ['layer11']
    return list(dict.fromkeys(kinds))

@torch.inference_mode()
def evaluate(split,seeds,methods,tag):
    started=time.time();all_scores={};regression=[];ranks=[]
    wanted_weights=[m for m in methods if m.startswith('token_')]
    for vi,view in enumerate(VIEWS):
        view_scores={}
        for kind in banks_for(methods):
            get=getter(split,view,kind)
            q=torch.from_numpy(get(SPLITS[split]).astype(np.float32)).to(D)
            output_names=[kind]+(wanted_weights if kind=='original' else [])
            stores={name:np.empty((len(seeds),len(KS),len(q),6),np.float32) for name in output_names}
            saved_weights=[]
            for si,seed in enumerate(seeds):
                for ki,k in enumerate(KS):
                    ids=old.support_ids(seed,k);x=torch.from_numpy(get(ids).astype(np.float32)).to(D)
                    w=weights(x,ids,view,seed,k) if kind=='original' and wanted_weights else {}
                    for name in wanted_weights if w else []:
                        saved_weights.append({'method':name,'seed':seed,'shot':k,'weights':w[name].cpu().tolist()})
                    for c in range(6):
                        samples=x[LABELS[ids]==c].reshape(-1,384);mu=samples.mean(0);z=samples-mu
                        oldki=[1,2,4,8,16].index(k)
                        torch.manual_seed(61000+vi*10000+seed*100+oldki*10+c)
                        _,sv,basis=torch.pca_lowrank(z,q=64,center=False,niter=3)
                        e=sv.square();rank=min(int(torch.searchsorted(e.cumsum(0)/e.sum(),torch.tensor(.99,device=D)))+1,64)
                        basis=basis[:,:rank];ranks.append({'kind':kind,'view':view,'seed':seed,'shot':k,'class_id':c,'rank':rank})
                        for start in range(0,len(q),96):
                            centered=q[start:start+96].reshape(-1,384)-mu
                            residual=(centered.square().sum(1)-(centered@basis).square().sum(1)).clamp_min(0).sqrt().reshape(-1,144)
                            stores[kind][si,ki,start:start+96,c]=residual.mean(1).cpu().numpy()
                            for name in wanted_weights if w else []:
                                # Use the identical mean operation at K1 to guarantee an exact fallback.
                                values=residual.mean(1) if k==1 else (residual*w[name]).sum(1)
                                stores[name][si,ki,start:start+96,c]=values.cpu().numpy()
                if seed%5==0 or si==len(seeds)-1:print('score',tag,view,kind,seed,round(time.time()-started,1),flush=True)
            if kind=='original':
                with np.load(old.BASE/'scores'/f'{split}_{view}.npz') as prior:
                    assert np.array_equal(prior['query_indices'],SPLITS[split])
                    reference=prior['pca_raw'][np.asarray(seeds)][:,[0,2,4]]
                    error=float(np.abs(stores[kind]-reference).max());assert error<2e-5,error
                    regression.append({'view':view,'max_abs_error':error})
                    stores[kind]=reference.copy()
                    for name in wanted_weights:
                        # Identical cached baseline scores remove sub-float regression noise from the declared fallback.
                        assert np.max(np.abs(stores[name][:,0]-reference[:,0]))<2e-5
                        stores[name][:,0]=reference[:,0]
                if saved_weights:save(f'weights_{tag}_{view}.json',saved_weights)
            for name,value in stores.items():
                assert np.isfinite(value).all()
                view_scores[name]=value
            del q,x;torch.cuda.empty_cache()
        for method in methods:
            if method=='last_layer':value=view_scores['layer11']
            elif method=='layer_scores':value=sum(view_scores[f'layer{i}'] for i in [8,9,10,11])/4
            else:value=view_scores[method]
            all_scores[(view,method)]=value
            np.savez_compressed(R/'scores'/f'{tag}_{view}_{method}.npz',scores=value,query_indices=SPLITS[split],seeds=seeds,shots=KS)
    rows=[];predictions={};y=LABELS[SPLITS[split]]
    for method in methods:
        a=all_scores[(VIEWS[0],method)];b=all_scores[(VIEWS[1],method)]
        pred=((a+b+a)/3).argmin(-1).astype(np.int8);predictions[method]=pred
        if method=='original':
            with np.load(old.BASE/'predictions'/f'{split}.npz') as prior:
                assert np.array_equal(pred,prior['view__dual_2to1'][np.asarray(seeds)][:,[0,2,4]])
        if method.startswith('token_'):assert np.array_equal(pred[:,0],predictions['original'][:,0])
        for si,seed in enumerate(seeds):
            for ki,k in enumerate(KS):rows.append({'split':split,'method':method,'seed':seed,'shot':k,**old.metrics(y,pred[si,ki])})
    np.savez_compressed(R/'predictions'/f'{tag}.npz',query_indices=SPLITS[split],query_labels=y,seeds=seeds,shots=KS,**predictions)
    df=pd.DataFrame(rows);df.to_csv(R/'reports'/f'{tag}_raw.csv',index=False)
    summary=df.groupby(['split','method','shot'])[['macro_f1','accuracy','balanced_accuracy']].agg(['mean','std']).reset_index()
    summary.columns=['_'.join(c).rstrip('_').replace('_std','_sd') for c in summary.columns]
    summary.to_csv(R/'reports'/f'{tag}_summary.csv',index=False)
    pd.DataFrame(ranks).to_csv(R/'reports'/f'{tag}_ranks.csv',index=False)
    save(f'regression_{tag}.json',regression)
    print(summary[['method','shot','macro_f1_mean','macro_f1_sd']].to_string(index=False),flush=True)
    return df

def select(df):
    mean=lambda m,k:float(df[(df.method==m)&(df.shot==k)].macro_f1.mean())
    best=lambda candidates:sorted(candidates,key=lambda m:(-mean(m,16),m))[0]
    representatives=[best(['csa_sum','csa_mean']),best(['last_layer','layer_scores']),'token_fisher']
    info=[]
    for m in representatives:
        gains={str(k):100*(mean(m,k)-mean('original',k)) for k in KS}
        a=df[(df.method==m)&(df.shot==16)].sort_values('seed').macro_f1.to_numpy()
        b=df[(df.method=='original')&(df.shot==16)].sort_values('seed').macro_f1.to_numpy()
        positive=int((a>b).sum())
        controls_ok=m!='token_fisher' or all(mean(m,16)>mean(c,16) for c in ['token_shuffle','token_energy'])
        eligible=gains['16']>=.2 and positive>=4 and gains['1']>=-.5 and gains['4']>=-.5 and controls_ok
        info.append({'method':m,'validation_gains_pp':gains,'positive_k16_draws':positive,'beats_weight_controls':controls_ok,'eligible':eligible})
    eligible=[r for r in info if r['eligible']]
    winner=sorted(eligible,key=lambda r:(-r['validation_gains_pp']['16'],r['method']))[0]['method'] if eligible else None
    lock={'family_representatives':representatives,'test_methods':['original']+representatives+['token_shuffle','token_energy'],
          'validation_decisions':info,'followup_winner':winner,'test_scoring_started':False,
          'validation_raw_sha256':old.sha(R/'reports/validation_pilot_raw.csv'),'historical_test_exposure':True,'lock_time_unix':time.time()}
    save('selection_lock.json',lock);print('SELECTION',json.dumps(lock),flush=True)
    return lock

def main():
    started=time.time()
    for folder in ['features','scores','predictions','reports']:(R/folder).mkdir(exist_ok=True)
    torch.set_num_threads(6);torch.cuda.set_device(D)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
    for seed in range(20):
        for k in KS:
            ids=old.support_ids(seed,k)
            assert len(np.unique(ids))==6*k and set(ids.tolist())<=set(SPLITS['train'].tolist())
            assert np.array_equal(np.bincount(LABELS[ids],minlength=6),np.full(6,k))
    for a,b in [('train','validation'),('train','test'),('validation','test')]:assert not np.intersect1d(SPLITS[a],SPLITS[b]).size
    sources=[Path(__file__),R/'protocol.md',Path(old.__file__),Path(screen.__file__),screen.WEIGHT_PATH,old.EXTRA/'protocol.json']
    hashes={str(p):old.sha(p) for p in sources};save('source_hashes.json',hashes)
    save('protocol.json',{'methods':METHODS,'shots':KS,'pilot_seeds':list(range(5)),'data':CFG['data'],
         'support_ids':{f'{seed}_{k}':old.support_ids(seed,k).tolist() for seed in range(20) for k in KS},
         'gradient_updates':0,'new_trainable_parameters':0,'selection_criterion':'See pre-execution protocol.md'})
    extract('validation',['layer8','layer9','layer10','layer11','csa_sum','csa_mean'])
    validation=evaluate('validation',list(range(5)),METHODS,'validation_pilot')
    lock=select(validation)
    test_kinds=[k for k in banks_for(lock['test_methods']) if k!='original']
    extract('test',test_kinds)
    test=evaluate('test',list(range(5)),lock['test_methods'],'test_pilot')
    follow_count=0
    if lock['followup_winner']:
        methods=['original',lock['followup_winner']]
        if lock['followup_winner']=='token_fisher':methods+=['token_shuffle','token_energy']
        for split in ['validation','test']:
            frame=evaluate(split,list(range(20)),methods,f'{split}_followup20');follow_count+=len(frame)
    assert all(old.sha(p)==v for p,v in hashes.items())
    save('completion.json',{'status':'complete','pilot_validation_evaluations':len(validation),'pilot_test_evaluations':len(test),
         'followup_evaluations':follow_count,'followup_winner':lock['followup_winner'],'gradient_updates':0,'new_trainable_parameters':0,
         'source_files_unchanged':True,'seconds':time.time()-started,'gpu':torch.cuda.get_device_name(D),'torch':torch.__version__})
    print('COMPLETE',round(time.time()-started,1),flush=True)

if __name__=='__main__':main()
