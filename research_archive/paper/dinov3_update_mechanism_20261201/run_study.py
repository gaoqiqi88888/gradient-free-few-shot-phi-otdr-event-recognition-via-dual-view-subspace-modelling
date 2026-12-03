from pathlib import Path
import importlib.util, json, time, hashlib, gc
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
R=Path(__file__).resolve().parent
OLD=R.parent/'dinov3_frozen_routes_20261201'
spec=importlib.util.spec_from_file_location('routes',OLD/'run_routes.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
b=r.b;D=r.D;KS=r.KS;VIEWS=r.VIEWS
r.R=R
START=time.time()
WINDOWS=[f'common_{i:02d}_{i+3:02d}' for i in range(1,10)]
DEPTHS=[f'common_{13-n:02d}_12' for n in [1,2,3,4,6,12]]
PRIMARY='common_09_12'
MECH=['random0','random1','random2','energy_shrink','shuffle','opposite','readout_only']
CORE=['native','tr',PRIMARY,'norm_mean','fixed_shrink']
VAL=list(dict.fromkeys(CORE+MECH+WINDOWS+DEPTHS))
ALIASES={PRIMARY:'update25_l4','norm_mean':'norm_mean','fixed_shrink':'shrink25_l4','common_12_12':'update25_l1'}
REUSE20={PRIMARY,'norm_mean','fixed_shrink'}
CHECKS=[];ENERGY=[];DIAG=[]
def dump(n,v):(R/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def progress(stage,**kw):
    x=dict(stage=stage,seconds=round(time.time()-START,1),**kw);dump('progress.json',x);print(json.dumps(x),flush=True)
def fpath(method,part,view):
    if method in ALIASES and (OLD/'features'/f'{ALIASES[method]}_{part}_{view}.npy').exists():
        return OLD/'features'/f'{ALIASES[method]}_{part}_{view}.npy'
    return R/'features'/f'{method}_{part}_{view}.npy'
r.fp=fpath
def blocks(method):
    if method.startswith('common_'):
        a,z=map(int,method.split('_')[1:]);return list(range(a-1,z))
    return list(range(8,12))
def source_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def direction_bank():
    bank={}
    for j in range(3):
        bank[f'random{j}']=[]
        for i in range(12):
            v=np.random.default_rng(29001+100*j+i).normal(size=384).astype(np.float32)
            v/=np.linalg.norm(v);bank[f'random{j}'].append(v)
    np.savez_compressed(R/'checks/random_directions.npz',**{k:np.stack(v) for k,v in bank.items()})
    return {k:torch.tensor(np.stack(v),device=D) for k,v in bank.items()}

@torch.inference_mode()
def extract(part,methods):
    needed=[m for m in methods if m not in ['native','tr'] and any(not fpath(m,part,v).exists() or (m not in ALIASES and not (R/'checks'/f'extract_{m}_{part}_{v}.json').exists()) for v in VIEWS)]
    if not needed:return
    model=b.timm.create_model('vit_small_patch16_dinov3',pretrained=False,num_classes=0,img_size=192,dynamic_img_size=True)
    model.load_state_dict(b.load_file(str(b.WEIGHT)),strict=True);model.eval().to(D)
    for p in model.parameters():p.requires_grad_(False)
    before=b.a.old.tensor_digest(model)
    dirs=direction_bank()
    permutations={i:torch.tensor(np.random.default_rng(38001+i).permutation(144),device=D) for i in range(12)}
    cap={};hooks=[]
    for i in range(12):
        def grab(mod,args,kwargs,i=i):cap[i]=(args,kwargs)
        hooks.append(model.blocks[i].register_forward_pre_hook(grab,with_kwargs=True))
    def common(delta):
        u=F.normalize(delta.mean(1),dim=-1)
        return .25*(delta*u[:,None]).sum(-1,keepdim=True)*u[:,None]
    def transform(x,y,i,method,audit=False):
        delta=y[:,5:]-x[:,5:];c=common(delta);target=c.norm(dim=(-1,-2),keepdim=True)
        if method.startswith('random'):
            u=dirs[method][i]
            z=(delta*u).sum(-1,keepdim=True)*u
            cn=z.norm(dim=(-1,-2),keepdim=True)
            assert bool(((cn>1e-12)|(target<1e-12)).all())
            correction=z*(target/cn.clamp_min(1e-12))
        elif method=='energy_shrink':
            correction=delta*(target/delta.norm(dim=(-1,-2),keepdim=True).clamp_min(1e-12))
        elif method=='shuffle':correction=c[:,permutations[i]]
        elif method=='opposite':correction=-c
        elif method=='fixed_shrink':correction=.25*delta
        else:correction=c
        if audit:
            d=delta.mean(1);independent=.25*((delta*d[:,None]).sum(-1,keepdim=True)/d.square().sum(-1,keepdim=True)[:,None].clamp_min(1e-24))*d[:,None]
            pe=float((c-independent).norm()/c.norm().clamp_min(1e-12));assert pe<1e-6,pe
            energy=float(((correction.norm(dim=(-1,-2),keepdim=True)-target).abs()/target.clamp_min(1e-12)).max())
            if method!='fixed_shrink':assert energy<1e-5,(method,energy)
            ENERGY.append(dict(part=part,method=method,block=i+1,projection_relative_error=pe,correction_energy_relative_error=energy))
        out=y.clone();out[:,5:]-=correction
        assert torch.equal(out[:,:5],y[:,:5])
        return out
    def branch(method,native_layers,inputs,audit=False):
        active=blocks(method);start=min(active)
        x=inputs[start][0][0];out=list(native_layers)
        for i in range(start,12):
            y=model.blocks[i](x,**inputs[i][1])
            if i in active:y=transform(x,y,i,method,audit)
            out[i]=y[:,5:];x=y
        return torch.stack(out[8:12]).mean(0)
    ids=b.PARTS[part]
    for view in VIEWS:
        pending=[m for m in needed if not (R/'checks'/f'extract_{m}_{part}_{view}.json').exists()]
        if not pending:continue
        arrays={m:np.lib.format.open_memmap(R/'features'/f'{m}_{part}_{view}.npy',mode='w+',dtype=np.float16,shape=(len(ids),144,384)) for m in pending}
        for st in range(0,len(ids),24):
            im=b.a.screen.make_images(b.a.TRACES[ids[st:st+24]],view,192,D)
            with torch.autocast('cuda',dtype=torch.float16):
                layers=model.forward_intermediates(im,indices=list(range(12)),norm=False,output_fmt='NLC',intermediates_only=True)
                inputs=dict(cap);z0=torch.stack(layers[8:12]).mean(0)
                if st==0:
                    ref=np.load(r.BASE/'features'/f'dinov3_{part}_{view}.npy',mmap_mode='r')[:len(im)]
                    err=float(abs(F.normalize(z0.float(),dim=-1).cpu().half().numpy().astype(np.float32)-ref.astype(np.float32)).max());assert err<1e-5,err
                    # Alpha0 is literally the original residual path, audited independently.
                    x=inputs[0][0][0];zero=[]
                    for i in range(12):
                        y=model.blocks[i](x,**inputs[i][1]);y=y.clone();y[:,5:]-=0*common(y[:,5:]-x[:,5:]);x=y;zero.append(y[:,5:])
                    err0=float((torch.stack(zero[8:12]).mean(0)-z0).abs().max());assert err0==0,err0
                    CHECKS.append(dict(part=part,view=view,native_cache_error=err,alpha0_error=err0))
                if part=='validation':
                    for i in range(12):
                        delta=layers[i]-inputs[i][0][0][:,5:]
                        dn=delta.square().sum((1,2)).clamp_min(1e-12)
                        energy=(4*common(delta)).square().sum((1,2))/dn
                        ratio=delta.norm(dim=(1,2))/inputs[i][0][0][:,5:].norm(dim=(1,2)).clamp_min(1e-12)
                        unit=F.normalize(delta,dim=-1)
                        cosine=(unit.sum(1).square().sum(-1)-144)/(144*143)
                        DIAG.append(dict(view=view,block=i+1,n=len(im),common_energy_sum=float(energy.sum()),update_ratio_sum=float(ratio.sum()),pair_cosine_sum=float(cosine.sum())))
                internal_z=None
                for method in pending:
                    if method=='readout_only':
                        if internal_z is None:internal_z=branch(PRIMARY,layers,inputs)
                        cmean=torch.stack([common(layers[i]-inputs[i][0][0][:,5:]) for i in range(8,12)]).mean(0)
                        target=(internal_z-z0).norm(dim=(-1,-2),keepdim=True)
                        cn=cmean.norm(dim=(-1,-2),keepdim=True)
                        assert bool(((cn>1e-12)|(target<1e-12)).all())
                        correction=cmean*(target/cn.clamp_min(1e-12));z=z0-correction
                        if st==0:
                            ee=float(((correction.norm(dim=(-1,-2),keepdim=True)-target).abs()/target.clamp_min(1e-12)).max());assert ee<1e-5
                            ENERGY.append(dict(part=part,view=view,method=method,pooled_correction_energy_relative_error=ee))
                    else:
                        z=branch(method,layers,inputs,audit=st==0)
                        if st==0:
                            hh=[]
                            for i in blocks(method):
                                def change(mod,args,out,i=i,method=method):return transform(args[0],out,i,method)
                                hh.append(model.blocks[i].register_forward_hook(change))
                            direct=model.forward_intermediates(im,indices=[8,9,10,11],norm=False,output_fmt='NLC',intermediates_only=True)
                            for h in hh:h.remove()
                            err=float((torch.stack(direct).mean(0)-z).abs().max());assert err==0,(method,err)
                            CHECKS.append(dict(part=part,view=view,method=method,full_forward_error=err))
                    value=F.normalize(z.float(),dim=-1);assert torch.isfinite(value).all()
                    arrays[method][st:st+len(im)]=value.cpu().half().numpy()
            if st%1200==0:progress('extract',part=part,view=view,records=min(st+24,len(ids)),total=len(ids),methods=len(pending))
        for method,arr in arrays.items():
            arr.flush();dump(f'checks/extract_{method}_{part}_{view}.json',dict(records=len(ids),method=method,complete=True))
        del arrays
    for h in hooks:h.remove()
    after=b.a.old.tensor_digest(model)
    assert before==after and all(not p.requires_grad and p.grad is None for p in model.parameters())
    dump(f'checks/extraction_{part}.json',dict(before=before,after=after,neural_updates=0,checks=CHECKS,energy_checks=ENERGY))
    if part=='validation':pd.DataFrame(DIAG).to_csv(R/'reports/native_layer_diagnostics_raw.csv',index=False)
    del model;gc.collect();torch.cuda.empty_cache()

def load_scores(method,part,view):
    if method in ['native','tr']:
        tag='dinov3_tr' if method=='tr' else 'dinov3'
        z=np.load(r.BASE/'scores'/f'{tag}_{part}_{view}.npz')
        assert np.array_equal(z['query_indices'],b.PARTS[part]);return z['scores'][:,r.KI]
    if method in REUSE20:
        z=np.load(OLD/'scores'/f'{ALIASES[method]}_{part}_{view}_20.npz')
    else:z=np.load(R/'scores'/f'{method}_{part}_{view}_20.npz')
    assert np.array_equal(z['query_indices'],b.PARTS[part]);return z['scores']

def evaluate(part,methods):
    rows=[]
    for method in methods:
        if method not in ['native','tr'] and method not in REUSE20:r.score(method,part,20)
        scores=(2*load_scores(method,part,'log_stft')+load_scores(method,part,'reshape64'))/3
        preds=scores.argmin(-1);y=b.a.Y[b.PARTS[part]]
        np.savez_compressed(R/'predictions'/f'{method}_{part}.npz',predictions=preds,scores=scores,query_indices=b.PARTS[part],query_labels=y,seeds=np.arange(20),shots=KS)
        for s in range(20):
            for j,k in enumerate(KS):
                p=preds[s,j];rows.append(dict(method=method,split=part,seed=s,K=k,f1=100*r.f1_score(y,p,average='macro'),accuracy=100*r.accuracy_score(y,p),ba=100*r.balanced_accuracy_score(y,p)))
        progress('evaluated',method=method,part=part)
    df=pd.DataFrame(rows);df.to_csv(R/'reports'/f'raw_{part}.csv',index=False)
    df.groupby(['method','K'])[['f1','accuracy','ba']].agg(['mean','std']).to_csv(R/'reports'/f'summary_{part}.csv')
    return df

def main():
    for d in ['checks','features','models','scores','predictions','reports']:(R/d).mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(6);b.threadpool_limits(6);torch.backends.cudnn.benchmark=False
    if not (R/'protocol.json').exists():
        dump('protocol.json',dict(created_at=time.time(),support_ids=b.HIST['support_ids'],windows=WINDOWS,depths=DEPTHS,mechanisms=MECH,core=CORE,validation_methods=VAL,K=KS,seeds=list(range(20)),alpha=.25,source=str(OLD),checkpoint_sha256=b.sha(b.WEIGHT),protocol_sha256=source_sha(R/'protocol.md'),code_sha256=source_sha(__file__)))
    extract('support',VAL);extract('validation',VAL)
    df=evaluate('validation',VAL)
    best=lambda ms:sorted(ms,key=lambda m:(-df[(df.method==m)&(df.K==16)].f1.mean(),m))[0]
    lock=dict(best_window=best(WINDOWS),best_depth=best(DEPTHS),locked_at=time.time(),endpoint='20-group validation K16 Macro-F1',selection_uses_test=False)
    dump('selection_lock.json',lock);progress('selection_locked',**lock)
    tests=list(dict.fromkeys(CORE+MECH+[lock['best_window'],lock['best_depth']]))
    extract('test',tests);evaluate('test',tests)
    dump('computation_complete.json',dict(seconds=time.time()-START,validation_methods=VAL,test_methods=tests,evaluations=60*(len(VAL)+len(tests)),selection=lock))
    progress('complete',evaluations=60*(len(VAL)+len(tests)))
if __name__=='__main__':main()
