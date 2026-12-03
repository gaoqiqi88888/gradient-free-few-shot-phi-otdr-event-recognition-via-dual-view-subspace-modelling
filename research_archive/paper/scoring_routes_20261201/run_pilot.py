"""Controlled five-draw screening of frozen-feature statistical classifiers."""
from pathlib import Path
import os,sys,json,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
R=Path(__file__).resolve().parent;P=R.parent
sys.path.insert(0,str(P/'reshape_grid50_20261201'))
import run_extension as ext
a=ext.a;D=a.D;KS=[1,4,16];SEEDS=list(range(20,25));VIEWS=a.VIEWS
OLD=P/'reshape_grid20_20261130';FIFTY=P/'reshape_grid50_20261201'
METHODS=['native','exact','shrink01','shrink03','orth_nll','joint_nll','time_diag','time_shift','shuffle_diag','shuffle_shift']
FUSIONS=['reliable_global','reliable_class','reliable_permuted']
CFG=json.loads((FIFTY/'protocol.json').read_text(encoding='utf-8'));ORDERS=CFG['support_orders']
SUPPORT=np.unique(np.concatenate([np.array([x for c in range(6) for x in ORDERS[str(s)][str(c)]]) for s in range(20,50)]))
LOOKUP={int(x):i for i,x in enumerate(SUPPORT)}
CHECKS=[];STATES=[];WEIGHTS=[]
def dump(name,x):(R/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def ids(s,k):return np.array([i for c in range(6) for i in ORDERS[str(s)][str(c)][:k]],np.int64)
def rngseed(vi,s,k,c):return 61000+vi*10000+s*100+[1,2,4,8,16].index(k)*10+c
def random_pca(x,seed):
    torch.manual_seed(seed);mu,u,_=a.screen.fit_pca(x,.99,64);return mu,u
def covariance(x):
    mu=x.mean(0);z=x-mu;return mu,z.T@z/(len(x)-1)
def eigmodel(cov):
    ev,u=torch.linalg.eigh(cov);ev=ev.flip(-1).clamp_min(0);u=u.flip(-1)
    top=ev[...,:64];r=(top.cumsum(-1)/top.sum(-1,keepdim=True).clamp_min(1e-20)<.99).sum(-1)+1;r=r.clamp(max=64)
    mask=torch.arange(64,device=D)<r[...,None]
    return u[...,:64]*mask[...,None,:],ev,r
def residual(q,mu,u):
    z=q-mu;return (z.square().sum(-1)-(z@u).square().sum(-1)).clamp_min(0)
def membership(view):
    with np.load(OLD/'geometry'/f'{view}.npz') as z:mass=z['mass']
    w=mass.reshape(144,4,1024).sum(-1).astype(np.float32)
    assert np.allclose(w.sum(1),1)
    perm=np.random.default_rng(76120180+VIEWS.index(view)).permutation(144)
    np.savez_compressed(R/'geometry'/f'{view}.npz',membership=w,permutation=perm)
    return {'time':torch.tensor(w,device=D),'shuffle':torch.tensor(w[perm],device=D)}
def segment_models(x,w):
    # Four overlapping weighted token populations; each record contributes equal total mass.
    flat=x.reshape(-1,384);weights=w.repeat(len(x),1);den=weights.sum(0)
    mu=weights.T@flat/den[:,None]
    z=flat[None]-mu[:,None]
    cov=torch.einsum('ns,snd,sne->sde',weights,z,z)/den[:,None,None]
    u,_,rank=eigmodel(cov);return mu,u,rank
def segment_score(q,model,w):
    mu,u,rank=model;flat=q.reshape(-1,384);dist=[]
    for j in range(4):
        rr=residual(flat,mu[j],u[j]).sqrt().reshape(len(q),144)
        dist.append(rr@w/w.sum(0)[None])
    mat=torch.stack(dist,-1) # record, query time segment, support time segment
    diag=mat.diagonal(dim1=1,dim2=2).mean(1)
    # Three fixed global shifts; edge segments repeat, all queries retain equal segment weights.
    ix=torch.arange(4,device=D)
    shifted=torch.stack([mat[:,ix,(ix+shift).clamp(0,3)].mean(1) for shift in [-1,0,1]])
    return diag,shifted.min(0).values
@torch.inference_mode()
def crossval(x,vi,s,k):
    if k==1:return np.zeros((6,1),np.float32)
    margins=[]
    for j in range(k):
        keep=[i for i in range(k) if i!=j];held=x[:,j];dist=[]
        for c in range(6):
            mu,u=random_pca(x[c,keep].reshape(-1,384),rngseed(vi,s,k,c)+1000000+j*1000)
            dist.append(residual(held,mu,u).sqrt().mean(-1))
        dist=torch.stack(dist,-1);own=dist.diagonal();masked=dist+torch.eye(6,device=D)*1e6;other=masked.min(-1).values
        margins.append(((other-own)/(other+own).clamp_min(1e-8)).cpu().numpy())
    return np.stack(margins,-1)
@torch.inference_mode()
def evaluate(split):
    qi=a.SPLITS[split];all_scores={};all_margins={}
    for vi,view in enumerate(VIEWS):
        print('LOAD',split,view,flush=True)
        q=torch.from_numpy(np.array(np.load(OLD/f'features/{split}/{view}_native.npy',mmap_mode='r'),dtype=np.float32)).to(D)
        support=np.load(FIFTY/'features'/f'{view}_native.npy')
        wm=membership(view)
        scores={m:np.empty((5,3,len(q),6),np.float32) for m in METHODS}
        with np.load(FIFTY/'scores'/f'{split}_{view}_native.npz') as z:expected=z['scores'][SEEDS][:,[0,2,4]]
        for si,s in enumerate(SEEDS):
            x16=torch.from_numpy(support[[LOOKUP[int(i)] for i in ids(s,16)]].astype(np.float32)).to(D).reshape(6,16,144,384)
            for ki,k in enumerate(KS):
                x=x16[:,:k];models=[]
                covs=[covariance(x[c].reshape(-1,384)) for c in range(6)]
                shared=torch.stack([v[1] for v in covs]).mean(0)
                margin_path=R/'cv'/f'{view}_{s}_{k}.npy'
                if split=='validation':
                    margins=crossval(x,vi,s,k);np.save(margin_path,margins)
                else:margins=np.load(margin_path)
                all_margins[vi,s,k]=margins
                for c,(mu,cov) in enumerate(covs):
                    m={};m['native']=random_pca(x[c].reshape(-1,384),rngseed(vi,s,k,c))
                    u,ev,rank=eigmodel(cov);r=int(rank);m['exact']=(mu,u)
                    sigma=((cov.trace()-ev[:r].sum())/(384-r)).clamp_min(cov.trace()/384*1e-4)
                    eig=ev[:r].clamp_min(sigma);logdet=eig.log().sum()+(384-r)*sigma.log()
                    for name,lam in [('shrink01',.1),('shrink03',.3)]:
                        shrunk=(1-lam)*cov+lam*shared+torch.eye(384,device=D)*(cov.trace()/384*1e-6)
                        su,_,sr=eigmodel(shrunk);m[name]=(mu,su)
                    for label,w in wm.items():m[label]=segment_models(x[c],w)
                    STATES.append(dict(split=split,view=view,seed=s,shot=k,cls=c,rank=r,sigma2=float(sigma)))
                    for st in range(0,len(q),96):
                        qb=q[st:st+96];z=qb-mu
                        for name in ['native','exact','shrink01','shrink03']:
                            values=residual(qb,*m[name]).sqrt().mean(-1)
                            scores[name][si,ki,st:st+len(qb),c]=values.cpu().numpy()
                        proj=z@u[:,:r];r2=(z.square().sum(-1)-proj.square().sum(-1)).clamp_min(0)
                        orth=(r2/sigma+(384-r)*sigma.log())/384
                        joint=(r2/sigma+(proj.square()/eig).sum(-1)+logdet)/384
                        scores['orth_nll'][si,ki,st:st+len(qb),c]=orth.mean(-1).cpu().numpy()
                        scores['joint_nll'][si,ki,st:st+len(qb),c]=joint.mean(-1).cpu().numpy()
                        for label,w in wm.items():
                            diag,shift=segment_score(qb,m[label],w)
                            scores[label+'_diag'][si,ki,st:st+len(qb),c]=diag.cpu().numpy()
                            scores[label+'_shift'][si,ki,st:st+len(qb),c]=shift.cpu().numpy()
                        if st==0 and c==0:
                            centered=qb-m['native'][0];basis=m['native'][1]
                            explicit=(centered-(centered@basis)@basis.T).norm(dim=-1).mean(-1)
                            err=float(np.max(np.abs(explicit.cpu().numpy()-scores['native'][si,ki,:len(qb),c])));assert err<2e-5
                            covfull=(u[:,:r]*eig)@u[:,:r].T+sigma*(torch.eye(384,device=D)-u[:,:r]@u[:,:r].T)
                            zd=z[0,:4].double();direct=(torch.einsum('nd,de,ne->n',zd,torch.linalg.inv(covfull.double()),zd)+torch.linalg.slogdet(covfull.double())[1])/384
                            ne=float((direct-joint[0,:4]).abs().max());assert ne<.003,ne
                            CHECKS.append(dict(split=split,view=view,seed=s,shot=k,residual_error=err,gaussian_error=ne))
                err=float(np.max(np.abs(scores['native'][si,ki]-expected[si,ki])));assert err<2e-5,err
            print('DONE',split,view,s,flush=True)
        for name,arr in scores.items():
            assert np.isfinite(arr).all();all_scores[view,name]=arr
            np.savez_compressed(R/'scores'/f'{split}_{view}_{name}.npz',scores=arr,query_indices=qi,shots=KS,seeds=SEEDS)
        del q,x16,x;torch.cuda.empty_cache()
    fused={m:(2*all_scores[VIEWS[0],m]+all_scores[VIEWS[1],m])/3 for m in METHODS}
    for mode in FUSIONS:
        out=np.empty_like(fused['native'])
        for si,s in enumerate(SEEDS):
            for ki,k in enumerate(KS):
                if k==1:w=np.full(6,2/3)
                else:
                    rel=np.stack([all_margins[v,s,k].mean(-1) for v in range(2)])
                    if mode=='reliable_global':rel=np.repeat(rel.mean(-1,keepdims=True),6,axis=1)
                    logits=rel/.1;logits-=logits.max(0,keepdims=True);prob=np.exp(logits);prob/=prob.sum(0,keepdims=True)
                    w=np.clip((k/(k+4))*prob[0]+(4/(k+4))*.5,.2,.8)
                    if mode=='reliable_permuted':w=np.roll(w,1)
                out[si,ki]=w*all_scores[VIEWS[0],'native'][si,ki]+(1-w)*all_scores[VIEWS[1],'native'][si,ki]
                WEIGHTS.append(dict(split=split,method=mode,seed=s,shot=k,stft_weights=w.tolist()))
        fused[mode]=out
    fused['equal']=(all_scores[VIEWS[0],'native']+all_scores[VIEWS[1],'native'])/2
    rows=[];preds={};y=a.Y[qi]
    for m,values in fused.items():
        pred=values.argmin(-1);preds[m]=pred
        if m in FUSIONS:assert np.array_equal(pred[:,0],preds['native'][:,0])
        for si,s in enumerate(SEEDS):
            for ki,k in enumerate(KS):
                cm=np.bincount(y*6+pred[si,ki],minlength=36).reshape(6,6);mf=(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
                assert abs(mf-f1_score(y,pred[si,ki],average='macro'))<1e-12
                rows.append(dict(split=split,method=m,seed=s,shot=k,macro_f1=mf*100,accuracy=100*cm.trace()/len(y)))
    with np.load(FIFTY/f'predictions_{split}.npz') as z:assert np.array_equal(preds['native'],z['native'][SEEDS][:,[0,2,4]])
    np.savez_compressed(R/f'predictions_{split}.npz',query_indices=qi,query_labels=y,seeds=SEEDS,shots=KS,**preds)
    df=pd.DataFrame(rows);df.to_csv(R/f'raw_{split}.csv',index=False)
    summary=df.groupby(['method','shot']).agg(mean=('macro_f1','mean'),sd=('macro_f1','std')).reset_index();summary.to_csv(R/f'summary_{split}.csv',index=False)
    print(summary[summary.shot==16].to_string(index=False),flush=True)
    if split=='validation':
        candidates=['shrink01','shrink03','joint_nll','time_diag','time_shift','reliable_global','reliable_class']
        means=summary[summary.shot==16].set_index('method')['mean'];winner=max(candidates,key=lambda m:means[m])
        def vector(m,k):return df[(df.method==m)&(df.shot==k)].sort_values('seed').macro_f1.to_numpy()
        d=vector(winner,16)-vector('native',16)
        controls={'shrink01':['exact'],'shrink03':['exact'],'joint_nll':['orth_nll'],'time_diag':['shuffle_diag'],'time_shift':['time_diag','shuffle_shift'],'reliable_global':['equal'],'reliable_class':['equal','reliable_permuted']}
        gate=bool(d.mean()>=.2 and (d>0).sum()>=4 and all((vector(winner,k)-vector('native',k)).mean()>=-.5 for k in [1,4]) and all(means[winner]>means[c] for c in controls[winner]))
        dump('selection_lock.json',dict(winner=winner,validation_gain=float(d.mean()),positive_draws=int((d>0).sum()),controls=controls[winner],gate_passed=gate,rule='Validation K16 mean across7 candidates; >=0.2pp, >=4/5 positive, K1/K4 loss <=0.5pp, beats controls. Engineering screen, not significance.',locked_at=time.time()))
def report():
    frames=[pd.read_csv(R/f'raw_{p}.csv') for p in ['validation','test']];df=pd.concat(frames);df.to_csv(R/'raw.csv',index=False)
    summary=df.groupby(['split','method','shot']).agg(mean=('macro_f1','mean'),sd=('macro_f1','std')).reset_index();summary.to_csv(R/'summary.csv',index=False)
    paired=[]
    for split in ['validation','test']:
        for k in KS:
            sub=df[(df.split==split)&(df.shot==k)];base=sub[sub.method=='native'].sort_values('seed').macro_f1.to_numpy()
            for m in METHODS+FUSIONS+['equal']:
                d=sub[sub.method==m].sort_values('seed').macro_f1.to_numpy()-base
                paired.append(dict(split=split,shot=k,method=m,gain=float(d.mean()),positive_draws=int((d>0).sum())))
    pd.DataFrame(paired).to_csv(R/'paired.csv',index=False)
    lock=json.loads((R/'selection_lock.json').read_text());names={'native':'原方案','exact':'精确PCA对照','shrink01':'协方差收缩0.1','shrink03':'协方差收缩0.3','orth_nll':'仅正交概率评分','joint_nll':'子空间内外联合概率评分','time_diag':'四段时间条件残差','time_shift':'四段时间残差＋有限移位','shuffle_diag':'打乱时间对应：四段','shuffle_shift':'打乱时间对应：四段＋移位','equal':'等权融合','reliable_global':'支持可靠性：全局权重','reliable_class':'支持可靠性：类别权重','reliable_permuted':'类别可靠性权重打乱对照'}
    lines=['# 冻结特征上的建模、评分与融合快速测试','',
      '固定STFT＋reshape、原版DINOv2注意力、末四层平均token。使用最近50组中第21–25组，各类K1/4/16，验证与测试各5013条。只使用当前6K条支持记录；零神经网络梯度更新，仍需统计拟合。固定配置先写protocol.json，验证集选择锁先于测试评价。所有预设方法均透明报告，不能按测试结果重选。','',
      '|方法|验证K16|测试K1|测试K4|测试K16|','|---|---:|---:|---:|---:|']
    def get(p,m,k):return summary[(summary.split==p)&(summary.method==m)&(summary.shot==k)].iloc[0]
    for m in METHODS+FUSIONS+['equal']:
        vals=[f'{get("validation",m,16)["mean"]:.3f}']+[f'{get("test",m,k)["mean"]:.3f} ± {get("test",m,k)["sd"]:.3f}' for k in KS]
        lines.append('|'+names[m]+'|'+'|'.join(vals)+'|')
    lines+=['',f'验证选择：{names[lock["winner"]]}；预设扩大实验门槛通过：{lock["gate_passed"]}。本次仅5组探索，不作显著性或创新成立判断。','',
      '收缩模型混合当前类别协方差与六类去均值协方差平均，保持均值不变，取前64特征值内部99%秩规则；精确PCA控制分解实现变化。概率模型使用低秩加各向同性尾部协方差，联合评分包含子空间内Mahalanobis项、正交项和完整logdet；仅正交对照不是完整384维概率密度。',
      '时间模型把原始4096样本分为4段，以视图源坐标覆盖权重估计各段类别子空间，再平均四段残差。有限移位比较-1/0/+1段，边界重复最近段且保留全部查询段；不是DTW、不是事件起点定位。打乱对照固定置乱144个token对应关系，支持与查询一致使用，保持模型数量和评分计算量。表示层已有全局混合，因此源坐标对应是先验，不是严格局部感受野。',
      '可靠性由平衡留一记录折估计：每折每类留出1条，其他6(K-1)条建模，计算held-out各类归一化正负距离间隔。温度0.1，按K/(K+4)向等权收缩，权重限制[0.2,0.8]；K1固定回退2:1。类别打乱将六类权重循环移1位。权重只来自当前支持集，没有使用查询标签；这仍属于目标域统计适配。',
      '对比仅限这些固定配置，不能宣称算法家族普遍有效或无效。已有测试反复参与开发、无采集分组，因此支持抽样变化不能证明跨采集泛化。没有自动组合模块、修改论文或发布数据。',
      f'核验：{len(df)}次指标均以混淆矩阵和sklearn双算；原方案逐样本预测与50组存档一致；显式残差向量、完整协方差高斯评分数值对照和K1融合回退检查通过。']
    (R/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump('verification.json',dict(status='pass',evaluations=len(df),baseline_predictions_identical=True,k1_fusion_fallback_identical=True,numerical_checks=CHECKS))
def main():
    start=time.time();torch.set_num_threads(6);torch.cuda.set_device(D);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
    for f in ['scores','geometry','cv']:(R/f).mkdir(exist_ok=True)
    for s in SEEDS:
        for k in KS:assert np.isin(ids(s,k),a.SPLITS['train']).all()
    dump('protocol.json',dict(seeds=SEEDS,shots=KS,views=VIEWS,methods=METHODS+FUSIONS+['equal'],support_ids={f'{s}_{k}':ids(s,k).tolist() for s in SEEDS for k in KS},data=a.CFG['data'],attention='native frozen',fusion='2:1 except explicit fusion controls',rank='99% within top64, not99% total spectrum',segments=4,shift_choices=[-1,0,1],shuffle_seeds=[76120180,76120181],covariance_shrinkage=[.1,.3],reliability_temperature=.1,reliability_shrinkage='K/(K+4) toward equal',reliability_clip=[.2,.8],k1_fallback='fixed2:1',selection='7 proposed candidates by validationK16; gate gain>=0.2pp >=4/5positive lowK loss<=.5pp and beats matched controls',test_policy='All predeclared candidates reported without test selection; no automatic expansion or combinations',neural_updates=0))
    hashes={str(p):ext.sha(p) for p in [Path(__file__),Path(a.screen.__file__),FIFTY/'protocol.json',OLD/'protocol.json']};dump('source_hashes.json',hashes)
    evaluate('validation');evaluate('test');report()
    pd.DataFrame(STATES).to_csv(R/'model_states.csv',index=False);dump('fusion_weights.json',WEIGHTS)
    assert all(ext.sha(Path(p))==h for p,h in hashes.items())
    dump('completion.json',dict(status='complete',seconds=time.time()-start,neural_updates=0,backbone_forward_calls=0,sources_unchanged=True))
    print('COMPLETE',round(time.time()-start,1),flush=True)
if __name__=='__main__':main()
