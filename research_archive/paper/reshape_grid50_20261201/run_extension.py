"""Fixed extension: preserve 20 historical draws, add 30 matched draws."""
from pathlib import Path
import os,sys,json,time,types
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score
R=Path(__file__).resolve().parent;P=R.parent;OLD=P/'reshape_grid20_20261130'
sys.path.insert(0,str(OLD))
import run_compare as previous
a=previous.a;KS=previous.KS;METHODS=previous.METHODS;sha=previous.formal.sha
ORDERS={};SUPPORT=None
def dump(name,obj):(R/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def ids(seed,k):return np.array([x for c in range(6) for x in ORDERS[str(seed)][str(c)][:k]],dtype=np.int64)
def setup():
    global SUPPORT
    historical=json.loads((OLD/'protocol.json').read_text(encoding='utf-8'))
    for seed in range(20):ORDERS[str(seed)]={str(c):a.old.ORDERS[str(seed)][str(c)][:16] for c in range(6)}
    for seed in range(20,50):
        rng=np.random.default_rng(76120100+seed-20)
        ORDERS[str(seed)]={str(c):rng.permutation(a.SPLITS['train'][a.Y[a.SPLITS['train']]==c])[:16].tolist() for c in range(6)}
    for seed in range(50):
        for k in KS:
            si=ids(seed,k);assert len(set(si))==6*k and np.isin(si,a.SPLITS['train']).all()
            assert np.array_equal(np.bincount(a.Y[si],minlength=6),np.full(6,k))
            if seed<20:assert si.tolist()==historical['support_ids'][f'{seed}_{k}']
    assert len({tuple(sorted(ids(s,16))) for s in range(50)})==50
    SUPPORT=np.unique(np.concatenate([ids(s,16) for s in range(20,50)]))
    protocol=dict(draws=50,historical_draws=20,new_draws=30,new_rng_seeds=list(range(76120100,76120130)),support_orders=ORDERS,
      shots=KS,methods=METHODS,views=a.VIEWS,data=a.CFG['data'],fusion='log-STFT:reshape64=2:1 fixed',bias_strength=1,modified_block=11,
      encoder='Frozen DINOv2-S/14; 168x168; average raw block8..11 outputs then token L2; FP16 cache',
      pca='q64 niter3; 99% of truncated spectrum; common seed 61000+view_index*10000+global_draw*100+K_index*10+class',
      inference='Per cohort and partition: K16 three pairs Holm3; secondary K1/2/4/8 three pairs Holm12. Paired t and 200000 Monte Carlo sign-flips, plus-one correction; NOT exact enumeration.',
      interpretation='Historical20, newly added30 and pooled50 separately. Extension requested after inspecting20; pooled p-values are exploratory, not a preplanned sequential confirmatory test. New30 fixed upfront but same historically inspected query split; not independent acquisition validation.',
      selection='None; no parameter tuning or sample-size-dependent stopping',neural_updates=0)
    if (R/'protocol.json').exists():assert json.loads((R/'protocol.json').read_text(encoding='utf-8'))==protocol
    else:dump('protocol.json',protocol)
    dump('support_checks.json',dict(training_only=True,balanced=True,distinct_complete_subsets=50,new_support_union=len(SUPPORT),historical20_exact=True))
@torch.inference_mode()
def extract(model,banks):
    attn=model.blocks[11].attn;native=attn.forward;capture={}
    hook=model.blocks[11].register_forward_pre_hook(lambda m,args:capture.update(x=args[0]))
    for view in a.VIEWS:
        if (R/f'extracted_{view}.json').exists():continue
        arrays={m:np.lib.format.open_memmap(R/'features'/f'{view}_{m}.npy',mode='w+',dtype=np.float16,shape=(len(SUPPORT),144,384)) for m in METHODS};checks=[]
        for st in range(0,len(SUPPORT),24):
            im=a.screen.make_images(a.TRACES[SUPPORT[st:st+24]],view,168,a.D);attn.forward=native
            with torch.autocast('cuda',dtype=torch.float16):
                layers=model.get_intermediate_layers(im,n=[8,9,10,11]);last=capture['x']
                for method in METHODS:
                    if method=='native':out=F.normalize(torch.stack(layers).mean(0).float(),dim=-1)
                    else:
                        a.STATE.update(bias=banks[(view,method.split('_')[0])],alpha=1.)
                        attn.forward=types.MethodType(a.modified_attention,attn)
                        final=model.blocks[11](last)[:,1:]
                        out=F.normalize(torch.stack([*layers[:3],final]).mean(0).float(),dim=-1)
                        if st==0:
                            direct=model.get_intermediate_layers(im,n=[8,9,10,11]);ref=F.normalize(torch.stack(direct).mean(0).float(),dim=-1)
                            err=float((out-ref).abs().max());assert err<1e-6;checks.append(dict(method=method,error=err))
                    values=out.cpu().half().numpy();assert np.isfinite(values).all();arrays[method][st:st+len(values)]=values
            if st%1200==0:print('EXTRACT',view,st,len(SUPPORT),flush=True)
        for arr in arrays.values():arr.flush()
        del arrays
        dump(f'extracted_{view}.json',dict(records=len(SUPPORT),checks=checks))
    hook.remove();attn.forward=native
@torch.inference_mode()
def score(view,method):
    vi=a.VIEWS.index(view);lookup={int(x):i for i,x in enumerate(SUPPORT)}
    support=np.load(R/'features'/f'{view}_{method}.npy')
    for split in ['validation','test']:
        dest=R/'scores'/f'{split}_{view}_{method}.npz'
        if dest.exists():continue
        qi=a.SPLITS[split];assert np.array_equal(np.load(OLD/f'features/{split}/indices.npy'),qi)
        q=torch.from_numpy(np.array(np.load(OLD/f'features/{split}/{view}_{method}.npy',mmap_mode='r'),dtype=np.float32)).to(a.D)
        out=np.empty((50,5,len(qi),6),np.float32)
        with np.load(OLD/'scores'/dest.name) as z:
            assert np.array_equal(z['shots'],KS) and np.array_equal(z['query_indices'],qi);out[:20]=z['scores']
        for seed in range(20,50):
            for ki,k in enumerate(KS):
                si=ids(seed,k);sx=torch.from_numpy(support[[lookup[int(i)] for i in si]].astype(np.float32)).to(a.D)
                for cls in range(6):
                    s=sx[a.Y[si]==cls].reshape(-1,384);torch.manual_seed(61000+vi*10000+seed*100+ki*10+cls)
                    mu,u,_=a.screen.fit_pca(s,.99,64)
                    for st in range(0,len(q),96):
                        z=q[st:st+96].reshape(-1,384)-mu
                        out[seed,ki,st:st+96,cls]=(z.square().sum(1)-(z@u).square().sum(1)).clamp_min(0).sqrt().reshape(-1,144).mean(1).cpu().numpy()
            if seed%10==9:print('SCORE',view,method,split,seed+1,flush=True)
        assert np.isfinite(out).all()
        np.savez_compressed(dest,scores=out,query_indices=qi,query_labels=a.Y[qi],shots=KS,seeds=np.arange(50))
        del q,sx;torch.cuda.empty_cache()
def analyze():
    rows=[];checks=[];historical_checks=[]
    for split in ['validation','test']:
        predictions={};qi=a.SPLITS[split];y=a.Y[qi]
        for method in METHODS:
            values=[]
            for view in a.VIEWS:
                with np.load(R/'scores'/f'{split}_{view}_{method}.npz') as z:
                    assert np.array_equal(z['query_indices'],qi) and np.array_equal(z['query_labels'],y);values.append(z['scores'])
            pred=((2*values[0]+values[1])/3).argmin(-1);predictions[method]=pred
            with np.load(OLD/f'predictions_{split}.npz') as z:assert np.array_equal(pred[:20],z[method]);historical_checks.append(True)
            for seed in range(50):
                for ki,k in enumerate(KS):
                    cm=np.bincount(y*6+pred[seed,ki],minlength=36).reshape(6,6);tp=cm.diagonal()
                    mf=(2*tp/(cm.sum(0)+cm.sum(1))).mean();checks.append(abs(mf-f1_score(y,pred[seed,ki],average='macro')))
                    rows.append(dict(split=split,method=method,seed=seed,shot=k,macro_f1=mf*100,accuracy=tp.sum()/len(y)*100))
        np.savez_compressed(R/f'predictions_{split}.npz',query_indices=qi,query_labels=y,**predictions)
    df=pd.DataFrame(rows);df.to_csv(R/'raw.csv',index=False);tables=[];paired=[]
    cohorts={'historical20':df[df.seed<20],'new30':df[df.seed>=20],'all50':df}
    for cohort,data in cohorts.items():
        table=data.groupby(['split','method','shot']).agg(mean=('macro_f1','mean'),sd=('macro_f1','std')).reset_index();table['cohort']=cohort;tables.append(table)
        for split in ['validation','test']:
            for family,shots in [('primary',[16]),('secondary',[1,2,4,8])]:
                items=[];diffs=[]
                for k in shots:
                    sub=data[(data.split==split)&(data.shot==k)]
                    vec=lambda m:sub[sub.method==m].sort_values('seed').macro_f1.to_numpy()
                    for m,ref in [('grid_100','native'),('grid_100','time_100'),('time_100','native')]:
                        d=vec(m)-vec(ref);n=len(d);se=d.std(ddof=1)/np.sqrt(n);delta=stats.t.ppf(.975,n-1)*se
                        items.append(dict(cohort=cohort,split=split,family=family,shot=k,method=m,reference=ref,n=n,gain=d.mean(),ci_low=d.mean()-delta,ci_high=d.mean()+delta,p_t=float(stats.ttest_rel(vec(m),vec(ref)).pvalue),positive_draws=int((d>0).sum())))
                        diffs.append(d)
                diffs=np.array(diffs);obs=np.abs(diffs.mean(1));counts=np.zeros(len(items),np.int64);rng=np.random.default_rng(76120150)
                for st in range(0,200000,5000):
                    signs=rng.integers(0,2,(5000,n),dtype=np.int8)*2-1
                    counts+=(np.abs(signs@diffs.T/n)>=obs[None]-1e-12).sum(0)
                ps=(counts+1)/200001;pt=previous.holm([x['p_t'] for x in items]);ph=previous.holm(ps)
                for j,x in enumerate(items):x.update(p_t_holm=pt[j],p_sign_flip_mc=ps[j],p_sign_flip_mc_holm=ph[j],family_size=len(items))
                paired.extend(items)
    summary=pd.concat(tables,ignore_index=True);summary.to_csv(R/'summary.csv',index=False);pd.DataFrame(paired).to_csv(R/'paired.csv',index=False)
    assert max(checks)<1e-12
    dump('verification.json',dict(status='pass',evaluations=len(rows),new_evaluations=900,sklearn_checks=len(checks),max_metric_error=max(checks),historical20_predictions_exact=all(historical_checks)))
    names={'native':'原版注意力','time_100':'TR时间关系偏置','grid_100':'二维位置偏置'}
    lines=['# STFT＋reshape：50组固定方案复测','',
      '保留历史20组，新增固定随机抽取的30组，全部使用匹配支持集。固定STFT:reshape=2:1、偏置强度1、每类K=1/2/4/8/16；K16为96条有标签记录。新增支持特征统一提取；复用已验证的固定查询特征与历史20组类距离。无神经网络梯度更新，仍拟合支持集PCA。','',
      '本次扩样发生于查看20组结果后，因此合并50组统计是探索性稳定性分析，不是预先设计的序贯确证检验。新增30组在计算前固定，但仍使用历史查询集，不能视为独立采集验证。','',
      '|全部50组：测试Macro-F1 %|K1|K2|K4|K8|K16|','|---|---:|---:|---:|---:|---:|']
    for m in METHODS:
        sub=summary[(summary.cohort=='all50')&(summary.split=='test')&(summary.method==m)].set_index('shot')
        lines.append('|'+names[m]+'|'+'|'.join(f'{sub.loc[k,"mean"]:.3f} ± {sub.loc[k,"sd"]:.3f}' for k in KS)+'|')
    lines+=['','|支持组|分区|K16比较|增益/百分点|未校正95%CI|Holm t p|Holm MC sign-flip p|改善组数|','|---|---|---|---:|---|---:|---:|---:|']
    for x in paired:
        if x['shot']==16:
            lines.append(f'|{x["cohort"]}|{x["split"]}|{names[x["method"]]} vs {names[x["reference"]]}|{x["gain"]:+.4f}|[{x["ci_low"]:.4f}, {x["ci_high"]:.4f}]|{x["p_t_holm"]:.6g}|{x["p_sign_flip_mc_holm"]:.6g}|{x["positive_draws"]}/{x["n"]}|')
    lines+=['','每组别、每分区K16三项比较Holm校正；其余四个K的12项比较单独校正。sign-flip使用200000次Monte Carlo与加一修正，并非枚举50组的所有符号。历史20组本表也用MC复算，与旧精确p值可有轻微差异。组别之间未进一步校正，不应挑选最有利组别进行宣称。',
      '支持集可共享个别训练记录，所有组共享查询样本；统计反映固定数据集上的支持抽样敏感性。未知事件与资源成本未复测，论文和公开仓库未修改。',
      f'1500次评价（其中900次新增）全部与sklearn核对，最大误差{max(checks)}；历史20组预测完全保留。']
    (R/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(summary.query("cohort=='all50' and split=='test'").to_string(index=False),flush=True)
    print(pd.DataFrame(paired).query("shot==16 and cohort!='historical20'").to_string(index=False),flush=True)
def main():
    started=time.time();torch.set_num_threads(6);torch.cuda.set_device(a.D);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
    for d in ['geometry','features','scores']:(R/d).mkdir(exist_ok=True)
    setup();a.R=R
    sources=[Path(__file__),Path(previous.__file__),Path(a.__file__),Path(a.screen.__file__),a.screen.WEIGHT_PATH,OLD/'protocol.json']
    sources+=list((OLD/'scores').glob('*.npz'))
    sources+=list((OLD/'features/validation').glob('*.npy'))+list((OLD/'features/test').glob('*.npy'))
    hashes={str(p):sha(p) for p in sources};dump('source_hashes.json',hashes)
    banks=a.build_biases();model=a.screen.load_backbone(a.D);before=a.old.tensor_digest(model)
    assert all(not p.requires_grad for p in model.parameters());extract(model,banks)
    after=a.old.tensor_digest(model);assert before==after
    del model,banks;torch.cuda.empty_cache()
    for view in a.VIEWS:
        for method in METHODS:score(view,method)
    analyze();assert all(sha(Path(p))==h for p,h in hashes.items())
    dump('completion.json',dict(status='complete',seconds=time.time()-started,neural_updates=0,weights_before=before,weights_after=after,sources_unchanged=True))
    print('COMPLETE',round(time.time()-started,1),flush=True)
if __name__=='__main__':main()
