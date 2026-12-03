"""Prospective DINOv3 interventions; private local validation screen, zero gradients."""
from pathlib import Path
import os, sys, json, time, importlib.util, types, gc
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from timm.layers.pos_embed_sincos import apply_rot_embed_cat
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score
from scipy import stats
R=Path(__file__).resolve().parent
BASE=R.parent/'dinov2_dinov3_tr20_20261201_1753'
spec=importlib.util.spec_from_file_location('comparison',BASE/'run_comparison.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
D=b.D; VIEWS=b.VIEWS; KS=[1,4,16]; KI=[0,2,4]
INTERNAL=['csa_mean_l1','csa_blend_l1','csa_mean_l4',
 'entmax_l1','entmax_blend_l1','entmax_blend_l4',
 'temp080_l1','temp125_l1','update25_l1','update25_l4',
 'shrink25_l1','register_half_l1','register_half_l4']
READOUT=['layer_scores','norm_mean','last_layer']
METHODS=['native','tr']+INTERNAL+READOUT
KINDS=INTERNAL+['norm_mean']+[f'layer{i}' for i in range(8,12)]
START=time.time(); CHECKS=[]; STATE={'mode':'identity','calls':0}
def dump(n,o): (R/n).write_text(json.dumps(o,indent=2,ensure_ascii=False),encoding='utf-8')
def progress(stage,**kw):
    o=dict(stage=stage,seconds=round(time.time()-START,1),**kw)
    dump('progress.json',o);print(json.dumps(o),flush=True)
def fp(kind,part,view):return R/'features'/f'{kind}_{part}_{view}.npy'
def sp(kind,part,view,n):return R/'scores'/f'{kind}_{part}_{view}_{n}.npz'
def entmax(z):
    z=(z-z.max(-1,keepdim=True).values)/2
    zs=z.sort(-1,descending=True).values
    rho=torch.arange(1,z.shape[-1]+1,device=z.device,dtype=z.dtype)
    mean=zs.cumsum(-1)/rho; mean2=zs.square().cumsum(-1)/rho
    tau=mean-((1-rho*(mean2-mean.square()))/rho).clamp_min(0).sqrt()
    support=(tau<=zs).sum(-1,keepdim=True).clamp_min(1)
    return (z-tau.gather(-1,support-1)).clamp_min(0).square()

def attention(self,x,rope=None,attn_mask=None,is_causal=False):
    assert attn_mask is None and not is_causal and self.gate is None
    assert self.qkv is not None and self.num_prefix_tokens==5
    B,N,C=x.shape
    if self.q_bias is None:qkv=self.qkv(x)
    else:
        bias=torch.cat((self.q_bias,self.k_bias,self.v_bias))
        if self.qkv_bias_separate:qkv=self.qkv(x)+bias
        else:qkv=F.linear(x,self.qkv.weight,bias)
    q,k,v=qkv.reshape(B,N,3,self.num_heads,self.head_dim).permute(2,0,3,1,4).unbind(0)
    q,k=self.q_norm(q),self.k_norm(k)
    assert rope is not None
    q=torch.cat([q[:,:,:5],apply_rot_embed_cat(q[:,:,5:],rope,half=self.rotate_half)],dim=2).type_as(v)
    k=torch.cat([k[:,:,:5],apply_rot_embed_cat(k[:,:,5:],rope,half=self.rotate_half)],dim=2).type_as(v)
    native=F.scaled_dot_product_attention(q,k,v,dropout_p=0.)
    mode=STATE['mode']
    if mode=='identity': hh=native
    elif mode.startswith('csa'):
        corr=(F.scaled_dot_product_attention(q,q,v,dropout_p=0.)+F.scaled_dot_product_attention(k,k,v,dropout_p=0.))*.5
        alpha=.25 if 'blend' in mode else 1.
        hh=(1-alpha)*native+alpha*corr
    elif mode.startswith('temp'):
        temp=.8 if mode.startswith('temp080') else 1.25
        hh=F.scaled_dot_product_attention(q/temp,k,v,dropout_p=0.)
    elif mode.startswith('register'):
        mask=torch.zeros(N,N,device=x.device,dtype=q.dtype)
        mask[5:,:5]=np.log(.5)
        hh=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
    elif mode.startswith('entmax'):
        with torch.autocast('cuda',enabled=False):
            ep=entmax(q.float()@k.float().transpose(-2,-1)*self.scale)
            assert float((ep.sum(-1)-1).abs().max())<2e-4
            sparse=(ep@v.float()).to(v.dtype)
        alpha=.25 if 'blend' in mode else 1.
        hh=(1-alpha)*native+alpha*sparse
    else: raise ValueError(mode)
    # Preserve all CLS/register query outputs, not just the CLS token.
    if mode!='identity':
        hh=hh.clone();hh[:,:,:5]=native[:,:,:5]
        assert torch.equal(hh[:,:,:5],native[:,:,:5])
    STATE['calls']+=1
    return self.proj_drop(self.proj(self.norm(hh.transpose(1,2).reshape(B,N,C))))

@torch.inference_mode()
def extract(part,kinds):
    if not kinds:return
    model=b.timm.create_model('vit_small_patch16_dinov3',pretrained=False,num_classes=0,img_size=192,dynamic_img_size=True)
    model.load_state_dict(b.load_file(str(b.WEIGHT)),strict=True)
    model.eval().to(D)
    for p in model.parameters():p.requires_grad_(False)
    digest=b.a.old.tensor_digest(model)
    capture={};hooks=[];native={}
    for i in range(8,12):
        def grab(mod,args,kwargs,i=i):capture[i]=(args,kwargs)
        hooks.append(model.blocks[i].register_forward_pre_hook(grab,with_kwargs=True))
        native[i]=model.blocks[i].attn.forward
    def restore():
        for i in range(8,12):model.blocks[i].attn.forward=native[i]
    def configure(mode):
        restore();STATE['mode']=mode
        if not mode.startswith(('update','shrink')):
            for i in (range(8,12) if mode.endswith('l4') else [11]):
                model.blocks[i].attn.forward=types.MethodType(attention,model.blocks[i].attn)
    def suffix(mode,cap,layers):
        configure(mode)
        start=8 if mode.endswith('l4') else 11
        x=cap[start][0][0];kw=cap[start][1]
        outs=list(layers[:start-8])
        for i in range(start,12):
            y=model.blocks[i](x,**kw)
            if mode.startswith(('update','shrink')):
                delta=y[:,5:]-x[:,5:]
                if mode.startswith('update'):
                    u=F.normalize(delta.mean(1),dim=-1)
                    corr=(delta*u[:,None]).sum(-1,keepdim=True)*u[:,None]
                else:corr=delta
                y=y.clone();y[:,5:]-=.25*corr
            outs.append(y[:,5:]);x=y
        return b.raw_readout(outs)
    ix=b.PARTS[part]
    for view in VIEWS:
        pending=[k for k in kinds if not (R/'checks'/f'extract_{k}_{part}_{view}.json').exists()]
        if not pending:continue
        arrays={k:np.lib.format.open_memmap(fp(k,part,view),mode='w+',dtype=np.float16,shape=(len(ix),144,384)) for k in pending}
        for start in range(0,len(ix),24):
            images=b.a.screen.make_images(b.a.TRACES[ix[start:start+24]],view,192,D)
            with torch.autocast('cuda',dtype=torch.float16):
                restore()
                layers=model.forward_intermediates(images,indices=[8,9,10,11],norm=False,output_fmt='NLC',intermediates_only=True)
                cap=dict(capture)
                if start==0:
                    ref=np.load(BASE/'features'/f'dinov3_{part}_{view}.npy',mmap_mode='r')[:len(images)]
                    err=float(np.abs(b.raw_readout(layers).cpu().half().numpy().astype(np.float32)-ref.astype(np.float32)).max())
                    assert err<1e-5,(part,view,err)
                    STATE['mode']='identity'
                    model.blocks[11].attn.forward=types.MethodType(attention,model.blocks[11].attn)
                    identity=model.blocks[11](*cap[11][0],**cap[11][1])[:,5:]
                    e=float((identity-layers[-1]).abs().max());assert e<1e-5,e
                    CHECKS.append(dict(part=part,view=view,cache_error=err,identity_error=e))
                    restore()
                for kind in pending:
                    if kind.startswith('layer'):out=F.normalize(layers[int(kind[5:])-8].float(),dim=-1)
                    elif kind=='norm_mean':out=F.normalize(torch.stack([F.normalize(z.float(),dim=-1) for z in layers]).mean(0),dim=-1)
                    else:
                        out=suffix(kind,cap,layers)
                        if start==0 and not kind.startswith(('update','shrink')):
                            configure(kind)
                            direct=model.forward_intermediates(images,indices=[8,9,10,11],norm=False,output_fmt='NLC',intermediates_only=True)
                            e=float((b.raw_readout(direct)-out).abs().max());assert e<1e-6,(kind,e)
                            CHECKS.append(dict(part=part,view=view,method=kind,full_forward_error=e))
                    assert torch.isfinite(out).all()
                    arrays[kind][start:start+len(images)]=out.cpu().half().numpy()
            if start%1200==0:progress('extract',part=part,view=view,records=min(start+24,len(ix)),total=len(ix),variants=len(pending))
        for k,arr in arrays.items():
            arr.flush();dump(f'checks/extract_{k}_{part}_{view}.json',dict(samples=len(ix),kind=k,complete=True))
        del arrays
    restore()
    for hook in hooks:hook.remove()
    after=b.a.old.tensor_digest(model)
    assert digest==after and all(not p.requires_grad and p.grad is None for p in model.parameters())
    dump(f'checks/extraction_{part}.json',dict(checks=CHECKS,weight_before=digest,weight_after=after,neural_updates=0,trainable_parameters=0,calls=STATE['calls']))
    del model;gc.collect();torch.cuda.empty_cache()

def load_scores(method,part,view,n):
    if method in ['native','tr']:
        tag='dinov3_tr' if method=='tr' else 'dinov3'
        z=np.load(BASE/'scores'/f'{tag}_{part}_{view}.npz')
        assert np.array_equal(z['query_indices'],b.PARTS[part])
        return z['scores'][:n,KI]
    return np.load(sp(method,part,view,n))['scores']

@torch.inference_mode()
def score(kind,part,n):
    for vi,view in enumerate(VIEWS):
        dest=sp(kind,part,view,n)
        if dest.exists():continue
        support=np.load(fp(kind,'support',view),mmap_mode='r')
        qi=b.PARTS[part]
        q=torch.tensor(np.array(np.load(fp(kind,part,view),mmap_mode='r'),dtype=np.float32),device=D)
        out=np.empty((n,3,len(qi),6),np.float32)
        for seed in range(n):
            for j,k in enumerate(KS):
                si=b.ids(seed,k)
                sx=torch.tensor(np.array(support[[b.LOOKUP[int(i)] for i in si]],dtype=np.float32),device=D)
                for cls in range(6):
                    statepath=R/'models'/f'{kind}_{view}_{seed}_{k}_{cls}.pt'
                    if statepath.exists():mu,u=torch.load(statepath,weights_only=True,map_location=D)
                    else:
                        torch.manual_seed(61000+vi*10000+seed*100+KI[j]*10+cls)
                        mu,u,_=b.a.screen.fit_pca(sx[b.a.Y[si]==cls].reshape(-1,384),.99,64)
                        torch.save([mu.cpu(),u.cpu()],statepath)
                    assert float((u.T@u-torch.eye(u.shape[1],device=D)).abs().max())<1e-4
                    for st in range(0,len(q),96):
                        z=q[st:st+96].reshape(-1,384)-mu
                        r=(z.square().sum(1)-(z@u).square().sum(1)).clamp_min(0).sqrt()
                        if seed==0 and j==0 and cls==0 and st==0:
                            explicit=(z-(z@u)@u.T).norm(dim=1)
                            e=float((r-explicit).abs().max());assert e<2e-4,e
                        out[seed,j,st:st+96,cls]=r.reshape(-1,144).mean(1).cpu().numpy()
        np.savez_compressed(dest,scores=out,query_indices=qi,query_labels=b.a.Y[qi],shots=KS,seeds=np.arange(n))
        progress('score',method=kind,part=part,view=view,groups=n)
        del q;torch.cuda.empty_cache()

def kinds_for(methods):
    kinds=[]
    for m in methods:
        if m in ['native','tr']:continue
        if m=='layer_scores':kinds.extend([f'layer{i}' for i in range(8,12)])
        elif m=='last_layer':kinds.append('layer11')
        else:kinds.append(m)
    return list(dict.fromkeys(kinds))

def evaluate(methods,part,n):
    for kind in kinds_for(methods):score(kind,part,n)
    rows=[]
    for method in methods:
        views=[]
        for view in VIEWS:
            if method=='layer_scores':s=sum(load_scores(f'layer{i}',part,view,n) for i in range(8,12))/4
            elif method=='last_layer':s=load_scores('layer11',part,view,n)
            else:s=load_scores(method,part,view,n)
            views.append(s)
        fused=(2*views[0]+views[1])/3
        preds=fused.argmin(-1)
        np.savez_compressed(R/'predictions'/f'{method}_{part}_{n}.npz',predictions=preds,scores=fused,query_indices=b.PARTS[part],query_labels=b.a.Y[b.PARTS[part]],shots=KS,seeds=np.arange(n))
        y=b.a.Y[b.PARTS[part]]
        for seed in range(n):
            for j,k in enumerate(KS):
                pred=preds[seed,j]
                rows.append(dict(method=method,split=part,groups=n,seed=seed,K=k,f1=100*f1_score(y,pred,average='macro'),accuracy=100*accuracy_score(y,pred),ba=100*balanced_accuracy_score(y,pred)))
    df=pd.DataFrame(rows)
    df.to_csv(R/'reports'/f'raw_{part}_{n}.csv',index=False)
    df.groupby(['method','K'])[['f1','accuracy','ba']].agg(['mean','std']).to_csv(R/'reports'/f'summary_{part}_{n}.csv')
    return df

def select(df):
    records=[]
    for method in INTERNAL+READOUT:
        d={}
        for k in KS:
            v=df[(df.method==method)&(df.K==k)].sort_values('seed').f1.to_numpy()-df[(df.method=='native')&(df.K==k)].sort_values('seed').f1.to_numpy()
            d[k]=v
        eligible=bool(d[16].mean()>=.2 and (d[16]>0).sum()>=4 and min(d[1].mean(),d[4].mean())>=-.5)
        # Global shrinkage and temperature are generic controls, not named upgrades.
        if method.startswith(('shrink','temp')):eligible=False
        records.append(dict(method=method,family='internal' if method in INTERNAL else 'readout',gain={str(k):float(d[k].mean()) for k in KS},positive16=int((d[16]>0).sum()),eligible=eligible))
    winners=[]
    for family in ['internal','readout']:
        r=[x for x in records if x['family']==family and x['eligible']]
        if r:winners.append(sorted(r,key=lambda x:(-x['gain']['16'],x['method']))[0]['method'])
    lock=dict(criterion='K16 >=0.2 pp; >=4/5 positive; K1,K4 loss <=0.5 pp; at most one winner/family',records=records,winners=winners,locked_before_test=True,locked_at=time.time())
    dump('selection_lock.json',lock);return winners

def main():
    for d in ['features','scores','models','predictions','reports','checks']:(R/d).mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(6);torch.backends.cudnn.benchmark=False
    b.threadpool_limits(6)
    protocol=dict(date='2026-12-01',source=str(BASE),checkpoint_sha256=b.sha(b.WEIGHT),methods=METHODS,internal=INTERNAL,readout_methods=READOUT,shots=KS,initial_seeds=list(range(5)),followup_seeds=list(range(20)),support_ids=b.HIST['support_ids'],neural_updates=0,training_free_definition='No OTDR neural gradient updates; class PCA is fitted on supports',view_fusion='2:1 fixed',readout='raw mean blocks8-11 then L2 unless explicitly named readout change',attention='Native RoPE applied to Q/K; all five prefix query outputs retained; prefixes remain available as keys/values',selection='At most one internal and one readout; five-group validation gate in protocol.md; lock before test',test_status='Historically development exposed; not independent confirmatory test')
    if not (R/'protocol.json').exists():dump('protocol.json',protocol)
    extract('support',KINDS);extract('validation',KINDS)
    df=evaluate(METHODS,'validation',5)
    winners=select(df)
    progress('validation_selection_complete',winners=winners)
    if winners:
        methods=['native','tr']+winners
        evaluate(methods,'validation',20)
        extract('test',kinds_for(winners))
        evaluate(methods,'test',20)
    dump('computation_complete.json',dict(seconds=time.time()-START,winners=winners,screen_evaluations=len(METHODS)*5*3,followup_evaluations=(len(winners)+2)*20*3*2 if winners else 0))
    progress('complete',winners=winners)
if __name__=='__main__':main()
