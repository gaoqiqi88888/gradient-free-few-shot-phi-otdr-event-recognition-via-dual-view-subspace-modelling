"""Fixed entmax-full extension to TR's original 20 paired support draws."""
from pathlib import Path
import os,sys,json,time,math,hashlib
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score,accuracy_score,balanced_accuracy_score
from scipy import stats
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parent;P=R.parent
sys.path.insert(0,str(P/'dino_internal_probe_20261201'));import run_probe as pilot
a=pilot.a;D=pilot.D;VIEWS=pilot.VIEWS
OLD=P/'reshape_grid20_20261130';PREV=P/'dino_internal_probe_20261201'
SEEDS=list(range(20));KS=[1,2,4,8,16];METHODS=['native','time_100','entmax_full']
HIST=json.loads((OLD/'protocol.json').read_text(encoding='utf-8'))
SUPPORT=np.unique(np.concatenate([HIST['support_ids'][f'{s}_16'] for s in SEEDS]))
LOOKUP={int(i):j for j,i in enumerate(SUPPORT)}
START=time.time();CHECKS=[];TIMES=[]

def dump(name,obj):(R/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def progress(stage,**kw):
    obj=dict(stage=stage,elapsed_seconds=round(time.time()-START,2),**kw)
    dump('progress.json',obj);print(json.dumps(obj),flush=True)
def ids(s,k):return np.array(HIST['support_ids'][f'{s}_{k}'],dtype=np.int64)
def query_path(split,view,method):
    return (OLD if method=='time_100' else PREV)/f'features/{split}/{view}_{method}.npy'

@torch.inference_mode()
def encode(model,traces,view,bias,fixture=False):
    capture={};block=model.blocks[11];attn=block.attn
    hook=block.register_forward_pre_hook(lambda mod,args:capture.update(x=args[0]))
    image=a.screen.make_images(traces,view,168,D)
    with torch.autocast('cuda',dtype=torch.float16):
        layers=model.get_intermediate_layers(image,n=[8,9,10,11]);last=capture['x']
        xx=block.norm1(last)
        q,k,v=attn.qkv(xx).reshape(len(last),145,3,attn.num_heads,attn.head_dim).permute(2,0,3,1,4).unbind(0)
        q,k=attn.q_norm(q),attn.k_norm(k)
        native=F.scaled_dot_product_attention(q,k,v,dropout_p=0.)
        tr=F.scaled_dot_product_attention(q,k,v,attn_mask=bias.to(q.dtype),dropout_p=0.)
    with torch.autocast('cuda',enabled=False):
        logits=q.float()@k.float().transpose(-1,-2)*attn.scale
        probability=pilot.entmax15(logits)
        assert (probability.sum(-1)-1).abs().max()<1e-4
        entmax=(probability@v.float()).to(native.dtype)
        entmax[:,:,0]=native[:,:,0]
    output={}
    with torch.autocast('cuda',dtype=torch.float16):
        output['native']=F.normalize(torch.stack(layers).mean(0).float(),dim=-1).half().cpu().numpy()
        for name,heads in [('time_100',tr),('entmax_full',entmax)]:
            hh=attn.norm(heads.transpose(1,2).reshape(len(last),145,attn.attn_dim))
            projected=attn.proj_drop(attn.proj(hh))
            z=last+block.drop_path1(block.ls1(projected))
            final=z+block.drop_path2(block.ls2(block.mlp(block.norm2(z))))
            out=F.normalize(torch.stack([*layers[:3],final[:,1:]]).mean(0).float(),dim=-1)
            output[name]=out.half().cpu().numpy()
    hook.remove()
    if fixture:
        np.savez_compressed(R/'checks'/f'{view}_attention.npz',q=q[:1].float().cpu().numpy(),k=k[:1].float().cpu().numpy(),v=v[:1].float().cpu().numpy(),
            entmax_probability=probability[:1].cpu().numpy(),entmax_heads=entmax[:1].float().cpu().numpy(),native_heads=native[:1].float().cpu().numpy(),tr_heads=tr[:1].float().cpu().numpy(),bias=bias.cpu().numpy())
    return output

@torch.inference_mode()
def extract_support_and_audit(model):
    np.save(R/'features/indices.npy',SUPPORT)
    assert np.array_equal(SUPPORT,np.load(OLD/'features/support/indices.npy'))
    traces=np.load(a.CFG['data']['traces'],mmap_mode='r')
    for view in VIEWS:
        time_bias=np.load(OLD/'geometry'/f'{view}.npz')['time_bias']
        bias=torch.zeros((145,145),device=D);bias[1:,1:]=torch.tensor(time_bias,device=D)
        # Same query batch shape as the original extraction, including the final short batch.
        for split in ['validation','test']:
            qi=a.SPLITS[split]
            for m in METHODS:
                assert np.array_equal(np.load(query_path(split,view,m).parent/'indices.npy'),qi)
            for st in [0,len(qi)//24*24]:
                batch=qi[st:st+24]
                values=encode(model,traces[batch],view,bias)
                for m,value in values.items():
                    ref=np.load(query_path(split,view,m),mmap_mode='r')[st:st+len(batch)]
                    err=float(np.abs(value.astype(np.float32)-ref.astype(np.float32)).max())
                    assert err<1e-5,(split,view,m,err)
                    CHECKS.append(dict(check='query_replay',split=split,view=view,method=m,start=st,error=err))
        arrays={m:np.lib.format.open_memmap(R/'features'/f'{view}_{m}.npy',mode='w+',dtype=np.float16,shape=(len(SUPPORT),144,384)) for m in METHODS}
        elapsed=time.time();maxerr={m:0. for m in ['native','time_100']}
        for st in range(0,len(SUPPORT),24):
            batch=SUPPORT[st:st+24];values=encode(model,traces[batch],view,bias,fixture=st==0)
            for m,arr in values.items():
                assert np.isfinite(arr).all();arrays[m][st:st+len(batch)]=arr
                if m in maxerr:
                    old=np.load(OLD/f'features/support/{view}_{m}.npy',mmap_mode='r')[st:st+len(batch)]
                    maxerr[m]=max(maxerr[m],float(np.abs(arr.astype(np.float32)-old.astype(np.float32)).max()))
            if st%480==0:progress('extract_support',view=view,records=min(st+24,len(SUPPORT)),total=len(SUPPORT))
        for ar in arrays.values():ar.flush()
        for m,e in maxerr.items():
            assert e<1e-5,(view,m,e)
            CHECKS.append(dict(check='support_replay',view=view,method=m,error=e))
        TIMES.append(dict(stage='extract_support',view=view,seconds=time.time()-elapsed))
        del arrays;torch.cuda.empty_cache()
    dump('checks/cache_replay.json',CHECKS)

@torch.inference_mode()
def score():
    for vi,view in enumerate(VIEWS):
        for method in METHODS:
            support=np.load(R/'features'/f'{view}_{method}.npy',mmap_mode='r')
            models={};t=time.time()
            for s in SEEDS:
                for ki,k in enumerate(KS):
                    records=ids(s,k)
                    x=torch.tensor(support[[LOOKUP[int(i)] for i in records]].astype(np.float32),device=D).reshape(6,k,144,384)
                    states=[]
                    for c in range(6):
                        torch.manual_seed(61000+vi*10000+s*100+ki*10+c)
                        mu,u,_=a.screen.fit_pca(x[c].reshape(-1,384),.99,64)
                        states.append(dict(mu=mu,u=u))
                    models[s,k]=states
                    torch.save([{n:v.cpu() for n,v in state.items()} for state in states],R/'models'/f'{view}_{method}_{s}_{k}.pt')
            TIMES.append(dict(stage='fit_support',view=view,method=method,seconds=time.time()-t))
            for split in ['validation','test']:
                qi=a.SPLITS[split]
                q=torch.tensor(np.array(np.load(query_path(split,view,method),mmap_mode='r'),dtype=np.float32),device=D)
                scores=np.empty((20,5,len(q),6),np.float32);t=time.time()
                for si,s in enumerate(SEEDS):
                    for ki,k in enumerate(KS):
                        for c,state in enumerate(models[s,k]):
                            mu,u=state['mu'],state['u']
                            for st in range(0,len(q),96):
                                qb=q[st:st+96];center=qb-mu
                                scores[si,ki,st:st+len(qb),c]=(center.square().sum(-1)-(center@u).square().sum(-1)).clamp_min(0).sqrt().mean(-1).cpu().numpy()
                    if s%5==4:progress('score',split=split,view=view,method=method,draws=s+1,total=20)
                assert np.isfinite(scores).all()
                np.savez_compressed(R/'scores'/f'{split}_{view}_{method}.npz',scores=scores,query_indices=qi,query_labels=a.Y[qi],seeds=SEEDS,shots=KS)
                if method!='entmax_full':
                    prev=np.load(OLD/'scores'/f'{split}_{view}_{method}.npz')['scores']
                    err=float(np.abs(prev-scores).max());assert err<2e-5,(method,err)
                    CHECKS.append(dict(check='historical_score',split=split,view=view,method=method,error=err))
                TIMES.append(dict(stage='score',split=split,view=view,method=method,seconds=time.time()-t))
                del q;torch.cuda.empty_cache()
            del models,x;torch.cuda.empty_cache()

def holm(p):
    p=np.asarray(p);order=np.argsort(p);out=np.empty(len(p));out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))));return out

def analyze():
    rows=[];pc=[]
    for split in ['validation','test']:
        qi=a.SPLITS[split];y=a.Y[qi];preds={}
        for m in METHODS:
            ss=[np.load(R/'scores'/f'{split}_{v}_{m}.npz')['scores'] for v in VIEWS]
            pred=((2*ss[0]+ss[1])/3).argmin(-1);preds[m]=pred
            if m!='entmax_full':
                with np.load(OLD/f'predictions_{split}.npz') as z:assert np.array_equal(pred,z[m])
            for si,s in enumerate(SEEDS):
                for ki,k in enumerate(KS):
                    yy=pred[si,ki]
                    rows.append(dict(split=split,method=m,seed=s,shot=k,macro_f1=100*f1_score(y,yy,average='macro'),accuracy=100*accuracy_score(y,yy),balanced_accuracy=100*balanced_accuracy_score(y,yy)))
                    cm=np.bincount(y*6+yy,minlength=36).reshape(6,6)
                    f=200*cm.diagonal()/(cm.sum(0)+cm.sum(1));recall=100*cm.diagonal()/cm.sum(1)
                    for c,cls in enumerate(a.CFG['data']['class_names']):pc.append(dict(split=split,method=m,seed=s,shot=k,cls=cls,f1=f[c],recall=recall[c]))
        np.savez_compressed(R/f'predictions_{split}.npz',query_indices=qi,query_labels=y,seeds=SEEDS,shots=KS,**preds)
    df=pd.DataFrame(rows);df.to_csv(R/'raw.csv',index=False)
    df.groupby(['split','method','shot']).agg(mean=('macro_f1','mean'),sd=('macro_f1','std'),accuracy=('accuracy','mean'),ba=('balanced_accuracy','mean')).reset_index().to_csv(R/'summary.csv',index=False)
    perclass=pd.DataFrame(pc);perclass.to_csv(R/'per_class_raw.csv',index=False)
    perclass.groupby(['split','method','shot','cls']).agg(f1=('f1','mean'),recall=('recall','mean')).reset_index().to_csv(R/'per_class_summary.csv',index=False)
    pairs=[]
    for split in ['validation','test']:
        items=[];diffs=[]
        for k in KS:
            sub=df[(df.split==split)&(df.shot==k)]
            def vec(m,col):return sub[sub.method==m].sort_values('seed')[col].to_numpy()
            for ref in ['native','time_100']:
                d=vec('entmax_full','macro_f1')-vec(ref,'macro_f1');delta=stats.t.ppf(.975,19)*d.std(ddof=1)/math.sqrt(20)
                items.append(dict(split=split,shot=k,method='entmax_full',reference=ref,gain=float(d.mean()),ci_low=float(d.mean()-delta),ci_high=float(d.mean()+delta),positive_draws=int((d>0).sum()),p_t=float(stats.ttest_rel(vec('entmax_full','macro_f1'),vec(ref,'macro_f1')).pvalue),accuracy_gain=float((vec('entmax_full','accuracy')-vec(ref,'accuracy')).mean())))
                diffs.append(d)
        diff=np.array(diffs);count=np.zeros(10,np.int64);obs=np.abs(diff.mean(1))
        with threadpool_limits(limits=2):
            for st in range(0,2**20,8192):
                signs=2*((np.arange(st,st+8192,dtype=np.uint32)[:,None]>>np.arange(20,dtype=np.uint32))&1).astype(float)-1
                count+=(np.abs(signs@diff.T/20)>=obs[None]-1e-12).sum(0)
        ps=count/2**20;pt=holm([i['p_t'] for i in items]);ph=holm(ps)
        for j,item in enumerate(items):item.update(p_t_holm=float(pt[j]),p_sign_flip=float(ps[j]),p_sign_flip_holm=float(ph[j]),family_size=10)
        pairs.extend(items)
    pd.DataFrame(pairs).to_csv(R/'paired.csv',index=False)

def main():
    if (R/'protocol.json').exists():raise RuntimeError('Refuse to overwrite existing run.')
    for d in ['checks','features','models','scores']:(R/d).mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.cuda.set_device(D);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    for s in SEEDS:
        for k in KS:
            ix=ids(s,k);assert len(np.unique(ix))==6*k and np.isin(ix,a.SPLITS['train']).all()
            assert np.array_equal(a.Y[ix],np.repeat(np.arange(6),k))
    protocol=dict(created_at=time.time(),data=a.CFG['data'],seeds=SEEDS,shots=KS,methods=METHODS,
        support_ids={f'{s}_{k}':ids(s,k).tolist() for s in SEEDS for k in KS},support_union=len(SUPPORT),
        setting='original private6class, STFT128hop32 + reshape64, 168x168, score fusion2:1; last block only; raw blocks8-11 mean L2 FP16',
        entmax='exact unchanged full entmax1.5 replacement from five-draw pilot; original CLS query output retained; no TR bias combined',
        tr='time_100 original temporal geometry bias alpha1; frozen QKV and all other weights',
        budgets='6*K labeled records per draw, no additional support selection; union caching only',
        query='reuse fixed per-query features after first/full-batch and last/short-batch forward replay; no query-set state or adaptation',
        pca='refit all3 methods on matching new support features; q64 niter3 99% truncated spectrum; RNG61000+view*10000+seed*100+Kindex*10+class',
        statistics='primary descriptive K16; paired t unadjusted95%CI and exact2^20 two-sided sign-flip; all5K x2refs jointly Holm10 separately per partition; no significance claim across acquisitions',
        selection='none. Full replacement requested. No parameter/strength/backbone/view/fusion search. Previously inspected historical20 supports and queries; exploratory extension, not independent confirmatory study.',
        previous_pilot='seeds20-24 distinct draw identifiers; this20 group run uses0-19 to match TR20, does not include pilot5 in mean',
        neural_updates=0,script_sha256=pilot.sha(__file__),pilot_module_sha256=pilot.sha(pilot.__file__))
    dump('protocol.json',protocol)
    sources=[]
    for split in ['validation','test']:
        for view in VIEWS:
            for m in METHODS:
                path=query_path(split,view,m);sources.append(dict(path=str(path),size=path.stat().st_size,sha256=pilot.sha(path)))
    dump('source_hashes.json',sources)
    model=a.screen.load_backbone(D);before=pilot.digest(model)
    assert before==json.loads((PREV/'checks/weight_before.json').read_text())['sha256']
    assert not any(p.requires_grad for p in model.parameters())
    extract_support_and_audit(model);after=pilot.digest(model);assert before==after and all(p.grad is None for p in model.parameters())
    del model;torch.cuda.empty_cache()
    score();analyze();dump('checks/cache_replay.json',CHECKS)
    pd.DataFrame(TIMES).to_csv(R/'timings.csv',index=False)
    dump('completion.json',dict(complete=True,seconds=time.time()-START,finished_at=time.time(),weight_before=before,weight_after=after,neural_updates=0,evaluations=600))
    progress('complete')
    print(pd.read_csv(R/'summary.csv').query('split == "test"').to_string(index=False),flush=True)

if __name__=='__main__':main()
