"""Frozen DINO internal intervention pilot. All outputs stay private and local."""
from pathlib import Path
import os,sys,json,time,types,hashlib,math
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score,accuracy_score,balanced_accuracy_score
R=Path(__file__).resolve().parent;P=R.parent
sys.path.insert(0,str(P/'scoring_routes_20261201'));import run_pilot as old
a=old.a;D=old.D;KS=old.KS;SEEDS=old.SEEDS;VIEWS=old.VIEWS
SUPPORT=np.unique(np.concatenate([old.ids(s,16) for s in SEEDS]))
LOOKUP={int(i):j for j,i in enumerate(SUPPORT)}
TRACES=np.load(a.CFG['data']['traces'],mmap_mode='r')
METHODS=['native']+[f'{m}_{tag}' for tag in ['10','25'] for m in ['update','shrink','random_update','final_projection']]+['merge_none','merge_pa','merge_cal','merge_random','merge_radial','merge_angular','sink_relocate','sink_random','sink_empty','sink_duplicate','sink_suppress','entmax_full','entmax_blend','top24_blend']
FAMILIES={'update':['update_10','update_25'],'merge':['merge_cal'],'sink':['sink_relocate'],'entmax':['entmax_full','entmax_blend']}
CHECKS=[];TIMES=[];DIAG=[];START=time.time()

def dump(name,obj):(R/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def progress(stage,**kw):
    obj=dict(stage=stage,elapsed_seconds=round(time.time()-START,2),**kw)
    dump('checks/live_progress.json',obj);print(json.dumps(obj),flush=True)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def digest(model):
    h=hashlib.sha256()
    for n,t in model.state_dict().items():h.update(n.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def entmax15(logits):
    z=(logits-logits.max(-1,keepdim=True).values)/2
    zs=z.sort(-1,descending=True).values
    rho=torch.arange(1,z.shape[-1]+1,device=z.device,dtype=z.dtype)
    mean=zs.cumsum(-1)/rho;mean2=zs.square().cumsum(-1)/rho
    ss=rho*(mean2-mean.square())
    tau=mean-((1-ss)/rho).clamp_min(0).sqrt()
    support=(tau<=zs).sum(-1,keepdim=True).clamp_min(1)
    threshold=tau.gather(-1,support-1)
    return (z-threshold).clamp_min(0).square()

def projection(delta,direction):
    u=F.normalize(direction,dim=-1,eps=1e-12)
    return (delta*u[:,None]).sum(-1,keepdim=True)*u[:,None]

def update_variant(last,full,layers,mode,random_dir):
    alpha={'10':.1,'25':.25}[mode.rsplit('_',1)[1]]
    delta=(full[:,1:].float()-last[:,1:].float())
    common=projection(delta,delta.mean(1))
    if mode.startswith('update_'):correction=common
    elif mode.startswith('shrink_'):correction=delta
    elif mode.startswith('random_update_'):
        correction=projection(delta,random_dir[None].expand(len(delta),-1))
        # Match Frobenius intervention energy to targeted projection per record.
        correction*=common.norm(dim=(-1,-2),keepdim=True)/correction.norm(dim=(-1,-2),keepdim=True).clamp_min(1e-12)
    else:
        output=torch.stack(layers).mean(0).float()
        correction=projection(output,output.mean(1))
        correction*=((alpha*common/4).norm(dim=(-1,-2),keepdim=True)/correction.norm(dim=(-1,-2),keepdim=True).clamp_min(1e-12))
        return F.normalize(output-correction,dim=-1)
    final=full[:,1:].float()-alpha*correction
    return F.normalize((sum(l.float() for l in layers[:3])+final)/4,dim=-1)

def clusters(k,random=False):
    b,h,n,d=k.shape
    metric=F.normalize(k[:,:,1:].mean(1),dim=-1)
    left=metric[:,::2];right=metric[:,1::2]
    similarities=left@right.transpose(-1,-2)
    if random:
        generator=torch.Generator(device=D).manual_seed(2026120107)
        src=torch.randperm(72,generator=generator,device=D)[:36][None].expand(b,-1)
        dst=torch.randperm(72,generator=generator,device=D)[:36][None].expand(b,-1)
    else:
        values,destination=similarities.max(-1)
        src=values.topk(36,dim=-1).indices
        dst=destination.gather(-1,src)
    selected=torch.zeros((b,72),device=D,dtype=torch.bool).scatter_(1,src,True)
    keep=torch.arange(72,device=D)[None].expand(b,-1)[~selected].reshape(b,36)
    mapping=torch.empty((b,144),device=D,dtype=torch.long)
    mapping[:,1::2]=torch.arange(72,device=D)[None]
    mapping.scatter_(1,src*2,dst)
    mapping.scatter_(1,keep*2,torch.arange(72,108,device=D)[None].expand(b,-1))
    assignment=F.one_hot(mapping,108).float().transpose(1,2)
    sizes=assignment.sum(-1)
    assert (sizes>=1).all() and torch.equal(sizes.sum(-1),torch.full((b,),144.,device=D))
    return assignment,sizes

def merge_kv(k,v,assignment,sizes):
    kk=torch.einsum('bmn,bhnd->bhmd',assignment,k[:,:,1:])/sizes[:,None,:,None]
    vv=torch.einsum('bmn,bhnd->bhmd',assignment,v[:,:,1:])/sizes[:,None,:,None]
    return torch.cat([k[:,:,:1],kk],-2),torch.cat([v[:,:,:1],vv],-2),torch.cat([torch.ones_like(sizes[:,:1]),sizes],-1)

def select_token(t,index):
    return t.gather(-2,index[:,None,None,None].expand(-1,t.shape[1],1,t.shape[-1]))

def attention_variants(attn,last,modes,fixture=None):
    b,n,c=last.shape
    # norm1 is supplied by caller; all actual interventions are FP32 after original qkv.
    with torch.autocast('cuda',dtype=torch.float16):
        q,k,v=attn.qkv(last).reshape(b,n,3,attn.num_heads,attn.head_dim).permute(2,0,3,1,4).unbind(0)
        q,k=attn.q_norm(q),attn.k_norm(k)
        native=F.scaled_dot_product_attention(q,k,v,dropout_p=0.)
    with torch.autocast('cuda',enabled=False):
        q,k,v=q.float(),k.float(),v.float()
        logits=q@k.transpose(-1,-2)*attn.scale
        prob=logits.softmax(-1)
        output={}
        merged={}
        for kind in ['similarity','random']:
            if any(m.startswith('merge_') for m in modes):
                ass,size=clusters(k,random=kind=='random')
                merged[kind]=(*merge_kv(k,v,ass,size),ass)
        if any(m.startswith('entmax') for m in modes):
            ep=entmax15(logits)
            assert (ep.sum(-1)-1).abs().max()<1e-4
        for mode in modes:
            if mode.startswith('merge_'):
                kk,vv,size,ass=merged['random' if mode=='merge_random' else 'similarity']
                ll=q@kk.transpose(-1,-2)*attn.scale
                prior=size.log()[:,None,None,:]
                factor=math.sqrt(109/145)
                if mode=='merge_pa':ll=ll+prior
                elif mode in ['merge_cal','merge_random','merge_angular']:ll=factor*ll+(1-factor)*prior
                if mode in ['merge_cal','merge_random','merge_radial']:vv=vv*factor
                hh=ll.softmax(-1)@vv
            elif mode.startswith('entmax') or mode=='top24_blend':
                if mode=='top24_blend':
                    patch=prob[:,:,1:,1:];mass=patch.sum(-1,keepdim=True)
                    vals,ix=patch.topk(24,dim=-1)
                    sparse=torch.zeros_like(patch).scatter_(-1,ix,vals)
                    sparse=sparse/sparse.sum(-1,keepdim=True)*mass
                    pp=prob.clone();pp[:,:,1:,1:]=sparse
                else:pp=ep
                modified=pp@v
                amount=1. if mode=='entmax_full' else .25
                hh=(1-amount)*native.float()+amount*modified
            elif mode.startswith('sink_'):
                # Index selected from RAW residual-stream norms (provided separately).
                idx=STATE['sink'] if mode!='sink_random' else torch.full((b,),38,device=D,dtype=torch.long)
                original_k=select_token(k,idx);original_v=select_token(v,idx)
                if mode=='sink_suppress':
                    ll=logits.clone()
                    ll.scatter_add_(-1,idx[:,None,None,None].expand(b,q.shape[1],n,1),torch.full((b,q.shape[1],n,1),math.log(.5),device=D))
                    hh=ll.softmax(-1)@v
                else:
                    kk=k.clone();vv=v.clone()
                    extra_k,extra_v=original_k,original_v
                    if mode in ['sink_relocate','sink_random']:
                        # Source-grid neighbors repair the original KV slot; original KV is preserved as an extra slot.
                        i=idx-1;row=i//12;col=i%12
                        neighbors=torch.stack([torch.where(row>0,i-12,i),torch.where(row<11,i+12,i),torch.where(col>0,i-1,i),torch.where(col<11,i+1,i)],-1)+1
                        nk=torch.stack([select_token(k,neighbors[:,j]) for j in range(4)]).mean(0)
                        nv=torch.stack([select_token(v,neighbors[:,j]) for j in range(4)]).mean(0)
                        kk.scatter_(-2,idx[:,None,None,None].expand(b,k.shape[1],1,k.shape[-1]),nk)
                        vv.scatter_(-2,idx[:,None,None,None].expand(b,v.shape[1],1,v.shape[-1]),nv)
                    elif mode=='sink_empty':extra_k=torch.zeros_like(extra_k);extra_v=torch.zeros_like(extra_v)
                    kk=torch.cat([kk,extra_k],-2);vv=torch.cat([vv,extra_v],-2)
                    ll=q@kk.transpose(-1,-2)*attn.scale
                    if mode in ['sink_relocate','sink_random']:ll[:,:,:,-1]+=math.log(.5)
                    hh=ll.softmax(-1)@vv
            else:raise ValueError(mode)
            # Every internal attention intervention preserves the original CLS query output.
            hh[:,:,0]=native[:,:,0].float()
            output[mode]=hh.to(native.dtype)
        if fixture is not None:
            fixture.update(q=q[:1].cpu().numpy(),k=k[:1].cpu().numpy(),v=v[:1].cpu().numpy(),native_heads=native[:1].float().cpu().numpy(),sink_index=STATE['sink'][:1].cpu().numpy())
            for m,hv in output.items():fixture['heads_'+m]=hv[:1].float().cpu().numpy()
            if merged:
                for kind,(_,_,sz,ass) in merged.items():fixture['assignment_'+kind]=ass[:1].cpu().numpy();fixture['size_'+kind]=sz[:1].cpu().numpy()
            if 'ep' in locals():fixture['entmax_prob']=ep[:1].cpu().numpy()
        incoming=prob[:,:,1:,1:].mean((1,2))
        peak=incoming.gather(-1,(STATE['sink']-1)[:,None])[:,0]/incoming.mean(-1).clamp_min(1e-8)
    return output,peak

STATE={}

@torch.inference_mode()
def extract(model,split,modes):
    folder=R/'features'/split;folder.mkdir(exist_ok=True)
    records=SUPPORT if split=='support' else a.SPLITS[split]
    np.save(folder/'indices.npy',records)
    block=model.blocks[11];attn=block.attn;capture={}
    hook=block.register_forward_pre_hook(lambda m,args:capture.update(x=args[0]))
    attention_modes=[m for m in modes if not any(m.startswith(s) for s in ['update_','shrink_','random_update_','final_projection_']) and m!='native']
    random_dir=torch.tensor(np.random.default_rng(6120109).normal(size=384),device=D,dtype=torch.float32)
    for vi,view in enumerate(VIEWS):
        if (R/f'extracted_{split}_{view}.json').exists():continue
        arrays={m:np.lib.format.open_memmap(folder/f'{view}_{m}.npy',mode='w+',dtype=np.float16,shape=(len(records),144,384)) for m in modes}
        if split=='support':
            historical=np.load(old.FIFTY/'features'/f'{view}_native.npy',mmap_mode='r')
        else:historical=np.load(old.OLD/f'features/{split}/{view}_native.npy',mmap_mode='r')
        max_cache_error=0.;start=time.time()
        for st in range(0,len(records),24):
            ids=records[st:st+24]
            images=a.screen.make_images(TRACES[ids],view,168,D)
            with torch.autocast('cuda',dtype=torch.float16):
                layers=model.get_intermediate_layers(images,n=[8,9,10,11])
                last=capture['x'];full=block(last)
                assert torch.equal(full[:,1:],layers[-1])
                normed=block.norm1(last)
            norms=last[:,1:].float().norm(dim=-1)
            med=norms.median(-1).values
            peak,idx=norms.max(-1);STATE['sink']=idx+1
            fixture={} if st==0 else None
            heads,incoming=attention_variants(attn,normed,attention_modes,fixture)
            delta=full[:,1:].float()-last[:,1:].float()
            common=projection(delta,delta.mean(1))
            dnorm=delta.norm(dim=(-1,-2)).clamp_min(1e-8)
            raw_patch=F.normalize(full[:,1:].float(),dim=-1)
            coherence=(raw_patch.sum(1).square().sum(-1)-144)/(144*143)
            for j,index in enumerate(ids):
                DIAG.append(dict(split=split,view=view,index=int(index),max_norm_to_median=float(peak[j]/med[j]),sink_attention_ratio=float(incoming[j]),
                                 common_update_energy_fraction=float((common.norm(dim=(-1,-2))[j]/dnorm[j]).square()),mean_patch_cosine=float(coherence[j])))
            for mode in modes:
                if mode=='native':out=F.normalize(torch.stack(layers).mean(0).float(),dim=-1)
                elif mode in heads:
                    with torch.autocast('cuda',dtype=torch.float16):
                        hv=heads[mode]
                        h=attn.norm(hv.transpose(1,2).reshape(len(ids),145,attn.attn_dim))
                        attnout=attn.proj_drop(attn.proj(h))
                        z=last+block.drop_path1(block.ls1(attnout))
                        final=z+block.drop_path2(block.ls2(block.mlp(block.norm2(z))))
                        out=F.normalize(torch.stack([*layers[:3],final[:,1:]]).mean(0).float(),dim=-1)
                else:out=update_variant(last,full,layers,mode,random_dir)
                arr=out.half().cpu().numpy();assert np.isfinite(arr).all()
                arrays[mode][st:st+len(ids)]=arr
                if mode=='native':
                    expected=historical[[old.LOOKUP[int(i)] for i in ids]] if split=='support' else historical[st:st+len(ids)]
                    max_cache_error=max(max_cache_error,float(np.abs(arr.astype(np.float32)-expected.astype(np.float32)).max()))
                if st==0:
                    fixture['feature_'+mode]=arr[:1]
                    CHECKS.append(dict(check='feature_change',split=split,view=view,mode=mode,max_delta_from_native=float((out-F.normalize(torch.stack(layers).mean(0).float(),dim=-1)).abs().max())))
            if st==0:
                with torch.autocast('cuda',dtype=torch.float16):
                    nq,nk,nv=attn.qkv(normed).reshape(len(ids),145,3,attn.num_heads,attn.head_dim).permute(2,0,3,1,4).unbind(0)
                    nh=F.scaled_dot_product_attention(attn.q_norm(nq),attn.k_norm(nk),nv,dropout_p=0.)
                    oh=attn.norm(nh.transpose(1,2).reshape(len(ids),145,attn.attn_dim))
                    az=attn.proj_drop(attn.proj(oh));z=last+block.drop_path1(block.ls1(az))
                    identity=z+block.drop_path2(block.ls2(block.mlp(block.norm2(z))))
                identity_error=float((identity-full).abs().max());assert identity_error<1e-5
                CHECKS.append(dict(check='identity_block',split=split,view=view,error=identity_error))
                fixture.update(last=last[:1].float().cpu().numpy(),full=full[:1].float().cpu().numpy(),layers=torch.stack(layers)[:,:1].float().cpu().numpy(),random_direction=random_dir.cpu().numpy(),common=common[:1].cpu().numpy())
                np.savez_compressed(R/'checks'/f'{split}_{view}_fixture.npz',**fixture)
            if st%480==0:progress('extract',split=split,view=view,records=min(st+24,len(records)),total=len(records),methods=len(modes))
        for ar in arrays.values():ar.flush()
        assert max_cache_error<.002,(view,max_cache_error)
        dump(f'extracted_{split}_{view}.json',dict(records=len(records),methods=modes,seconds=time.time()-start,native_cache_max_error=max_cache_error))
        dump('checks/extraction_checks.json',CHECKS)
        pd.DataFrame(DIAG).to_csv(R/'diagnostics.csv',index=False)
        del arrays;torch.cuda.empty_cache()
    hook.remove()

@torch.inference_mode()
def score(split,modes):
    qi=a.SPLITS[split]
    for vi,view in enumerate(VIEWS):
        for mode in modes:
            dest=R/'scores'/f'{split}_{view}_{mode}.npz'
            if dest.exists():continue
            q=torch.tensor(np.array(np.load(R/f'features/{split}/{view}_{mode}.npy',mmap_mode='r'),dtype=np.float32),device=D)
            support=np.load(R/f'features/support/{view}_{mode}.npy',mmap_mode='r')
            out=np.empty((5,3,len(q),6),np.float32);start=time.time()
            for si,seed in enumerate(SEEDS):
                for ki,k in enumerate(KS):
                    ids=old.ids(seed,k)
                    x=torch.tensor(support[[LOOKUP[int(i)] for i in ids]].astype(np.float32),device=D).reshape(6,k,144,384)
                    models=[]
                    for c in range(6):
                        state=R/'models'/f'{view}_{mode}_{seed}_{k}_{c}.pt'
                        if split=='validation':
                            mu,u=old.random_pca(x[c].reshape(-1,384),old.rngseed(vi,seed,k,c))
                            torch.save(dict(mu=mu.cpu(),u=u.cpu(),support_ids=ids[c*k:(c+1)*k].tolist()),state)
                        else:
                            saved=torch.load(state,map_location=D,weights_only=True);mu,u=saved['mu'],saved['u']
                            assert saved['support_ids']==ids[c*k:(c+1)*k].tolist()
                        models.append((mu,u))
                        for st in range(0,len(q),96):
                            qb=q[st:st+96]
                            out[si,ki,st:st+len(qb),c]=old.residual(qb,mu,u).sqrt().mean(-1).cpu().numpy()
                        if si==0 and ki==0:
                            z=q[:1]-mu
                            explicit=(z-(z@u)@u.T).norm(dim=-1).mean(-1)
                            error=abs(float(explicit[0])-float(out[0,0,0,c]));assert error<2e-5
            assert np.isfinite(out).all()
            np.savez_compressed(dest,scores=out,seeds=SEEDS,shots=KS,query_indices=qi)
            TIMES.append(dict(stage='score',split=split,view=view,method=mode,seconds=time.time()-start))
            progress('scored',split=split,view=view,method=mode,seconds=round(time.time()-start,2))
            del q,x;torch.cuda.empty_cache()

def evaluate(split,modes):
    rows=[];preds={};qi=a.SPLITS[split];y=a.Y[qi]
    for m in modes:
        parts=[np.load(R/'scores'/f'{split}_{view}_{m}.npz')['scores'] for view in VIEWS]
        values=(2*parts[0]+parts[1])/3
        pred=values.argmin(-1);preds[m]=pred
        for si,s in enumerate(SEEDS):
            for ki,k in enumerate(KS):
                rows.append(dict(split=split,method=m,seed=s,shot=k,macro_f1=100*f1_score(y,pred[si,ki],average='macro'),accuracy=100*accuracy_score(y,pred[si,ki]),balanced_accuracy=100*balanced_accuracy_score(y,pred[si,ki])))
    np.savez_compressed(R/f'predictions_{split}.npz',query_indices=qi,query_labels=y,seeds=SEEDS,shots=KS,**preds)
    df=pd.DataFrame(rows);df.to_csv(R/f'raw_{split}.csv',index=False)
    sm=df.groupby(['method','shot']).agg(mean=('macro_f1','mean'),sd=('macro_f1','std'),accuracy=('accuracy','mean')).reset_index()
    sm.to_csv(R/f'summary_{split}.csv',index=False)
    return df,sm

def controls(m):
    if m.startswith('update_'):
        tag=m.split('_')[-1];return [s+'_'+tag for s in ['shrink','random_update','final_projection']]
    if m=='merge_cal':return ['merge_none','merge_pa','merge_random','merge_radial','merge_angular']
    if m=='sink_relocate':return ['sink_random','sink_empty','sink_duplicate','sink_suppress']
    return ['top24_blend']

def selection(df,sm):
    mean=sm.set_index(['method','shot'])['mean'];entries=[];test={'native'}
    diag=pd.read_csv(R/'diagnostics.csv');sp=diag[diag.split=='support']
    prevalence=float(((sp.max_norm_to_median>=3)&(sp.sink_attention_ratio>=3)).mean())
    def vec(m,k):return df[(df.method==m)&(df.shot==k)].sort_values('seed').macro_f1.to_numpy()
    for family,candidates in FAMILIES.items():
        for goal,keys in [('low_k',[1]),('general',[4,16])]:
            objective=lambda m:float(np.mean([mean[m,k] for k in keys]))
            winner=max(candidates,key=objective)
            gains=np.mean([vec(winner,k)-vec('native',k) for k in keys],axis=0)
            passed=gains.mean()>=.5 and (gains>0).sum()>=4
            if goal=='general':passed=passed and all(mean[winner,k]>mean['native',k] for k in keys) and mean[winner,1]-mean['native',1]>=-.5
            mc=all(objective(winner)>objective(c) for c in controls(winner))
            if family=='sink':mc=mc and prevalence>=.1
            entries.append(dict(family=family,goal=goal,winner=winner,gain=float(gains.mean()),positive_draws=int((gains>0).sum()),performance_pass=bool(passed),mechanism_pass=bool(mc),controls=controls(winner)))
            test.update([winner,*controls(winner)])
    result=dict(locked_at=time.time(),entries=entries,test_methods=sorted(test),sink_support_anomaly_prevalence=prevalence)
    dump('selection_lock.json',result);progress('selection_locked',**result)
    return result

def main():
    global START
    for folder in ['checks','features','scores','models']:(R/folder).mkdir(parents=True,exist_ok=True)
    if (R/'protocol.json').exists():raise RuntimeError('Existing protocol: do not silently overwrite or resume after failure.')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    protocol=dict(created_at=time.time(),script_sha256=sha(__file__),data=a.CFG['data'],seeds=SEEDS,shots=KS,views=VIEWS,
        support_ids={f'{s}_{k}':old.ids(s,k).tolist() for s in SEEDS for k in KS},methods=METHODS,families=FAMILIES,
        neural_updates=0,new_learned_parameters=0,changed_block=12,backbone='original DINOv2-S/14 frozen',
        features='raw block8..11 average then L2, FP16 cache; only last block modified; original CLS attention output preserved',
        pca='regenerated features and refitted support-only randomized PCA; q64 niter3 retain99% truncated spectrum; original paired seeds',
        scoring='mean token residual; STFT:reshape 2:1; no scoring change',
        update='alpha .1/.25 removes common patch-update direction; random direction intervention matches per-record Frobenius energy; final-only projection matches averaged update intervention energy',
        merge='fixed 144 patch KV to108, all145 queries retained, CLS KV retained; even-odd bipartite36 source merges; cluster counts; ratio109/145 includingCLS',
        calibration='official mrazhou/sqrt_r/calibration.py: alpha=sqrt(r), logits=alpha*logits+(1-alpha)*log(size), values*=alpha; local KV-only adaptation, not full paper reproduction',
        sink='one max raw norm patch KV relocated to extra slot, original slot replaced by4 grid-neighbor KV mean, extra logit += log(.5); raw patch queries unchanged. Fixed random location38, zero extra KV, duplicate-only, and direct logit penalty controls. Tests even if diagnosis absent; mechanism gate additionally needs>=10% support records norm/median>=3 and incoming attention ratio>=3.',
        entmax='entmax1.5 analytic sorted threshold, full or.25 blended attention output; same.25 top24 patch attention control preserving patch-toCLS probability',
        selection='per family lowK maximize meanK1; general meanK4/K16. Gates>=.5pp vs native and>=4/5 positive; general bothK positive and K1loss<=.5pp; mechanism beats all controls; sink additional diagnosis gate. Evaluate locked representatives and controls regardless of failed gate; never test-select replacements.',
        limitations='historically inspected test; 5 matched support draws exploratory not independent acquisition; same fixed views/pca; no manuscript/publication changes; merging last block only does not imply endtoend speedup')
    dump('protocol.json',protocol)
    model=a.screen.load_backbone(D);before=digest(model)
    assert not any(p.requires_grad for p in model.parameters()) and not model.training
    dump('checks/weight_before.json',dict(sha256=before,parameters=sum(p.numel() for p in model.parameters()),requires_grad=False))
    extract(model,'support',METHODS)
    extract(model,'validation',METHODS)
    score('validation',METHODS);df,sm=evaluate('validation',METHODS);locked=selection(df,sm)
    test_start=time.time();assert locked['locked_at']<test_start
    extract(model,'test',locked['test_methods']);score('test',locked['test_methods']);evaluate('test',locked['test_methods'])
    after=digest(model);assert before==after and not any(p.grad is not None for p in model.parameters())
    pd.DataFrame(TIMES).to_csv(R/'timings.csv',index=False)
    dump('checks/extraction_checks.json',CHECKS)
    raw=pd.concat([pd.read_csv(R/f'raw_{s}.csv') for s in ['validation','test']]);raw.to_csv(R/'raw.csv',index=False)
    raw.groupby(['split','method','shot']).agg(mean=('macro_f1','mean'),sd=('macro_f1','std'),accuracy=('accuracy','mean'),ba=('balanced_accuracy','mean')).reset_index().to_csv(R/'summary.csv',index=False)
    dump('completion.json',dict(complete=True,started_at=START,test_started_at=test_start,finished_at=time.time(),seconds=time.time()-START,weight_before=before,weight_after=after,neural_updates=0,no_gradients=True))
    progress('complete');print(pd.read_csv(R/'summary_test.csv').pivot(index='method',columns='shot',values='mean').round(3).to_string(),flush=True)

if __name__=='__main__':main()
