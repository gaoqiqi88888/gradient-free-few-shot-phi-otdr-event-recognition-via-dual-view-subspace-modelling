from pathlib import Path
import os, sys, json, time, hashlib
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import numpy as np
import torch
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score
R=Path(__file__).resolve().parent; P=R.parent
sys.path.insert(0,str(P/'tr_dino_revision_20261130_1835'))
import run_formal as formal
a=formal.a; KS=[1,2,4,8,16]; METHODS=['native','time_100','grid_100']
def dump(name,obj): (R/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
def holm(p):
    order=np.argsort(p); out=np.empty(len(p));out[order]=np.minimum(1,np.maximum.accumulate(np.array(p)[order]*(len(p)-np.arange(len(p)))))
    return out
@torch.inference_mode()
def score(view,method):
    vi=a.VIEWS.index(view); ids=np.load(R/'features/support/indices.npy'); lookup={int(x):i for i,x in enumerate(ids)}
    support=np.load(R/f'features/support/{view}_{method}.npy')
    for split in ['validation','test']:
        dest=R/'scores'/f'{split}_{view}_{method}.npz'
        if dest.exists(): continue
        qi=np.load(R/f'features/{split}/indices.npy');assert np.array_equal(qi,a.SPLITS[split])
        q=torch.from_numpy(np.array(np.load(R/f'features/{split}/{view}_{method}.npy',mmap_mode='r'),dtype=np.float32)).to(a.D)
        out=np.empty((20,5,len(qi),6),np.float32)
        for seed in range(20):
            for ki,k in enumerate(KS):
                si=a.old.support_ids(seed,k)
                sx=torch.from_numpy(support[[lookup[int(i)] for i in si]].astype(np.float32)).to(a.D)
                for cls in range(6):
                    s=sx[a.Y[si]==cls].reshape(-1,384)
                    torch.manual_seed(61000+vi*10000+seed*100+ki*10+cls)
                    mu,u,_=a.screen.fit_pca(s,.99,64)
                    for st in range(0,len(q),96):
                        z=q[st:st+96].reshape(-1,384)-mu
                        out[seed,ki,st:st+96,cls]=(z.square().sum(1)-(z@u).square().sum(1)).clamp_min(0).sqrt().reshape(-1,144).mean(1).cpu().numpy()
            if seed%5==4:print('SCORE',view,method,split,seed+1,flush=True)
        assert np.isfinite(out).all()
        np.savez_compressed(dest,scores=out,query_indices=qi,query_labels=a.Y[qi],shots=KS,seeds=np.arange(20))
        del q,sx;torch.cuda.empty_cache()
def analyze():
    rows=[];checks=[];replay=[]
    for split in ['validation','test']:
        predictions={}
        for m in METHODS:
            values=[]
            for v in a.VIEWS:
                with np.load(R/'scores'/f'{split}_{v}_{m}.npz') as z:
                    assert np.array_equal(z['query_indices'],a.SPLITS[split]);values.append(z['scores']);y=z['query_labels']
            pred=((2*values[0]+values[1])/3).argmin(-1);predictions[m]=pred
            if m!='native':
                previous=[]
                for v in a.VIEWS:
                    with np.load(P/'tr_dino_revision_20261130_1835/scores'/f'{split}_{v}_{m}.npz') as z:previous.append(z['pca_raw'])
                oldpred=((2*previous[0]+previous[1])/3).argmin(-1)
                replay.append(dict(split=split,method=m,changed_predictions=int((oldpred!=pred).sum()),total=int(pred.size)))
            for seed in range(20):
                for ki,k in enumerate(KS):
                    cm=np.bincount(y*6+pred[seed,ki],minlength=36).reshape(6,6);tp=cm.diagonal()
                    mf=(2*tp/(cm.sum(0)+cm.sum(1))).mean()
                    checks.append(abs(mf-f1_score(y,pred[seed,ki],average='macro')))
                    rows.append(dict(split=split,method=m,seed=seed,shot=k,macro_f1=mf*100,accuracy=100*tp.sum()/len(y)))
        np.savez_compressed(R/f'predictions_{split}.npz',query_indices=a.SPLITS[split],query_labels=y,**predictions)
    df=pd.DataFrame(rows);df.to_csv(R/'raw.csv',index=False)
    summary=df.groupby(['split','method','shot']).agg(mean=('macro_f1','mean'),sd=('macro_f1','std')).reset_index();summary.to_csv(R/'summary.csv',index=False)
    paired=[]
    for split in ['validation','test']:
        for family,shots in [('primary',[16]),('secondary',[1,2,4,8])]:
            items=[];diff=[]
            for k in shots:
                ds=df[(df.split==split)&(df.shot==k)]
                vec=lambda m:ds[ds.method==m].sort_values('seed').macro_f1.to_numpy()
                for m,ref in [('grid_100','native'),('grid_100','time_100'),('time_100','native')]:
                    d=vec(m)-vec(ref);se=d.std(ddof=1)/np.sqrt(20);delta=stats.t.ppf(.975,19)*se
                    items.append(dict(split=split,family=family,shot=k,method=m,reference=ref,gain=d.mean(),ci_low=d.mean()-delta,ci_high=d.mean()+delta,p_t=float(stats.ttest_rel(vec(m),vec(ref)).pvalue),positive_draws=int((d>0).sum())))
                    diff.append(d)
            diff=np.array(diff);count=np.zeros(len(items),np.int64);obs=np.abs(diff.mean(1))
            for st in range(0,2**20,8192):
                signs=2*((np.arange(st,st+8192,dtype=np.uint32)[:,None]>>np.arange(20,dtype=np.uint32))&1).astype(float)-1
                count+=(np.abs(signs@diff.T/20)>=obs[None]-1e-12).sum(0)
            pt=holm([i['p_t'] for i in items]);ps=holm(count/2**20)
            for j,item in enumerate(items):item.update(p_t_holm=pt[j],p_sign_flip=count[j]/2**20,p_sign_flip_holm=ps[j],family_size=len(items))
            paired.extend(items)
    pd.DataFrame(paired).to_csv(R/'paired.csv',index=False)
    assert max(checks)<1e-12
    dump('verification.json',dict(status='pass',evaluations=len(rows),sklearn_checks=len(checks),max_metric_error=max(checks),historical_replay=replay))
    names={'native':'原版注意力','time_100':'TR时间关系偏置','grid_100':'二维位置偏置'}
    lines=['# log-STFT + reshape：20组同条件注意力对比','',
      '私有六分类固定分区；相同20组嵌套支持集，每类K=1/2/4/8/16。融合固定log-STFT:reshape=2:1，偏置强度1。三方法统一批次重新提取特征并拟合支持集PCA，无神经网络梯度更新。K16共96条支持记录。',
      '输入168×168；冻结DINOv2-S/14；只修改最后block注意力logits；平均零索引8–11层原始输出再逐token L2归一化。PCA q64、niter3、99%截断谱规则，各方法相同随机种子。','',
      '|方法|K1|K2|K4|K8|K16|','|---|---:|---:|---:|---:|---:|']
    for m in METHODS:
        s=summary[(summary.split=='test')&(summary.method==m)].set_index('shot')
        lines.append('|'+names[m]+'|'+'|'.join(f'{s.loc[k,"mean"]:.3f} ± {s.loc[k,"sd"]:.3f}' for k in KS)+'|')
    lines+=['','测试Macro-F1%，均值±样本SD。','', '|K16配对比较|增益/百分点|未校正95%CI|Holm t p|Holm精确sign-flip p|正增益组数|','|---|---:|---|---:|---:|---:|']
    for r in paired:
        if r['split']=='test' and r['shot']==16:
            lines.append(f'|{names[r["method"]]} vs {names[r["reference"]]}|{r["gain"]:+.4f}|[{r["ci_low"]:.4f}, {r["ci_high"]:.4f}]|{r["p_t_holm"]:.6g}|{r["p_sign_flip_holm"]:.6g}|{r["positive_draws"]}/20|')
    lines+=['','主要K16三项比较每分区Holm校正；其余K的12项比较为单独次要家族。精确双侧sign-flip枚举2^20符号组合。支持抽样共享固定查询集，不代表独立采集重复。测试集历史已参与开发；本次固定比较不恢复未触碰测试集属性。此次没有调节权重或强度。',
      '这是历史20组（含早期5组），不是20个全新支持组；不要与5组均值直接比较。论文、代码发布和私有数据保持不变。未知事件与资源代价未重测。',
      f'全部{len(rows)}个指标与sklearn逐项核对，最大误差{max(checks)}。历史TR和grid预测重现情况见verification.json。']
    (R/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(summary[summary.split=='test'].to_string(index=False),flush=True)
    print(pd.DataFrame(paired).query("split=='test' and shot==16").to_string(index=False),flush=True)
def main():
    start=time.time();torch.set_num_threads(6);torch.cuda.set_device(a.D)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
    for d in ['geometry','features','scores']:(R/d).mkdir(exist_ok=True)
    a.R=R;a.SEEDS=list(range(20));a.KS=KS;a.SUPPORT=np.unique(np.concatenate([a.old.support_ids(s,16) for s in range(20)]))
    support={f'{s}_{k}':a.old.support_ids(s,k).tolist() for s in range(20) for k in KS}
    for key,ids in support.items():
        k=int(key.split('_')[1]);assert np.isin(ids,a.SPLITS['train']).all();assert len(set(ids))==6*k
        assert np.array_equal(np.bincount(a.Y[ids],minlength=6),np.full(6,k))
    dump('protocol.json',dict(views=a.VIEWS,methods=METHODS,shots=KS,draws=20,support_ids=support,data=a.CFG['data'],fusion='log-STFT:reshape64=2:1 fixed',strength=1,modified_block=11,primary='K16: grid-native, grid-TR, TR-native; Holm3 per partition',secondary='K1/2/4/8 same3pairs; Holm12 per partition',selection='None; fixed historical settings; historical test reuse',neural_updates=0))
    sources=[Path(__file__),Path(a.__file__),Path(a.screen.__file__),a.screen.WEIGHT_PATH]
    hashes={str(p):formal.sha(p) for p in sources};dump('source_hashes.json',hashes)
    banks=a.build_biases();model=a.screen.load_backbone(a.D);before=a.old.tensor_digest(model)
    assert all(not p.requires_grad for p in model.parameters())
    for part in ['support','validation','test']:
        if not (R/f'extraction_{part}.json').exists():a.extract(part,METHODS,model,banks)
    after=a.old.tensor_digest(model);assert before==after
    del model,banks;torch.cuda.empty_cache()
    for v in a.VIEWS:
        for m in METHODS:score(v,m)
    analyze()
    assert all(formal.sha(Path(p))==h for p,h in hashes.items())
    dump('completion.json',dict(status='complete',seconds=time.time()-start,weights_before=before,weights_after=after,neural_updates=0,source_hashes_unchanged=True))
    print('COMPLETE',round(time.time()-start,1),flush=True)
if __name__=='__main__':main()
