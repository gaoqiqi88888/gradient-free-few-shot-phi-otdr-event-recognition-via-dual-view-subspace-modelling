"""Saved-prediction audit, predeclared paired comparisons, and standalone report."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy import stats
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parent
OLD=R.parent/'dinov3_frozen_routes_20261201'
BASE=R.parent/'dinov2_dinov3_tr20_20261201_1753'
DATA=Path('C:/Users/rong/方案二_组合2/data_and_results')
Y=np.load(DATA/'norm_dataset_6class/labels.npy')
SPLITS=np.load(DATA/'fair_split_indices.npz')
KS=[1,4,16];PRIMARY='common_09_12'
ALIASES={PRIMARY:'update25_l4','norm_mean':'norm_mean','fixed_shrink':'shrink25_l4'}
REFS=['native','tr','norm_mean','fixed_shrink','energy_shrink','random_mean','shuffle','readout_only','opposite']
NAMES={'native':'原版DINOv3','tr':'TR','norm_mean':'分层归一化读出','fixed_shrink':'固定25%整体更新缩小',
 'energy_shrink':'同能量整体更新缩小','random0':'同能量随机方向A','random1':'同能量随机方向B','random2':'同能量随机方向C',
 'random_mean':'随机方向A/B/C指标均值','shuffle':'同能量patch错配','opposite':'反向增强公共更新','readout_only':'仅最终读出校正（同能量）'}
def name(m):
    if m.startswith('common_'):
        a,z=map(int,m.split('_')[1:]);return f'公共更新抑制：{a}–{z}块'
    return NAMES.get(m,m)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):(R/p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def holm(p):
    p=np.asarray(p);order=np.argsort(p);out=np.zeros(len(p))
    out[order]=np.maximum.accumulate(np.minimum(1,p[order]*(len(p)-np.arange(len(p)))))
    return out
def metric(cm):
    tp=np.diag(cm);row=cm.sum(1);col=cm.sum(0)
    f=np.divide(2*tp,row+col,out=np.zeros(6),where=row+col>0)
    rec=np.divide(tp,row,out=np.zeros(6),where=row>0)
    return [100*f.mean(),100*tp.sum()/cm.sum(),100*rec.mean()],f,rec
def viewscores(m,part,v):
    if m in ['native','tr']:
        tag='dinov3_tr' if m=='tr' else 'dinov3'
        z=np.load(BASE/'scores'/f'{tag}_{part}_{v}.npz');scores=z['scores'][:,[0,2,4]]
    elif m in ALIASES:
        z=np.load(OLD/'scores'/f'{ALIASES[m]}_{part}_{v}_20.npz');scores=z['scores']
    else:
        z=np.load(R/'scores'/f'{m}_{part}_{v}_20.npz');scores=z['scores']
    assert np.array_equal(z['query_indices'],SPLITS[part]);return scores
def table(df,methods):
    g=df.groupby(['method','K'])[['f1','accuracy']].agg(['mean','std'])
    out=['| 方法 | K=1 F1 | K=4 F1 | K=16 F1 | K=16 Accuracy |','|---|---:|---:|---:|---:|']
    for m in methods:
        vals=[f'{g.loc[(m,k),("f1","mean")]:.3f} ± {g.loc[(m,k),("f1","std")]:.3f}' for k in KS]
        out.append('| '+name(m)+' | '+' | '.join(vals)+f' | {g.loc[(m,16),("accuracy","mean")]:.3f} |')
    return '\n'.join(out)
def main():
    threadpool_limits(6)
    comp=read(R/'computation_complete.json');proto=read(R/'protocol.json');lock=read(R/'selection_lock.json')
    assert proto['support_ids']==read(BASE/'protocol.json')['support_ids']
    for s in range(20):
        for k in KS:
            ids=np.array(proto['support_ids'][f'{s}_{k}'])
            assert len(ids)==len(np.unique(ids))==6*k
            assert set(ids)<=set(SPLITS['train'])
            assert np.array_equal(np.bincount(Y[ids].astype(int),minlength=6),np.full(6,k))
    rows=[];classes=[];err=0.;ferr=0.;count=0
    for part in ['validation','test']:
        ref=pd.read_csv(R/'reports'/f'raw_{part}.csv')
        for m in comp[f'{part}_methods']:
            path=R/'predictions'/f'{m}_{part}.npz';z=np.load(path)
            yy=z['query_labels'];ix=z['query_indices'];pred=z['predictions'];ss=z['scores']
            assert pred.shape==(20,3,5013) and ss.shape==(20,3,5013,6)
            assert np.array_equal(ix,SPLITS[part]) and np.array_equal(yy,Y[ix])
            assert np.array_equal(z['seeds'],np.arange(20)) and np.array_equal(z['shots'],KS)
            assert np.isfinite(ss).all() and np.array_equal(pred,ss.argmin(-1))
            fused=(2*viewscores(m,part,'log_stft')+viewscores(m,part,'reshape64'))/3
            ee=float(abs(ss-fused).max());assert ee==0;ferr=max(ferr,ee)
            for s in range(20):
                for j,k in enumerate(KS):
                    cm=np.bincount(yy.astype(int)*6+pred[s,j],minlength=36).reshape(6,6)
                    vals,cf,cr=metric(cm)
                    rr=ref[(ref.method==m)&(ref.seed==s)&(ref.K==k)][['f1','accuracy','ba']].to_numpy()[0]
                    ee=float(abs(rr-vals).max());assert ee<1e-10;err=max(err,ee)
                    rows.append(dict(split=part,method=m,seed=s,K=k,f1=vals[0],accuracy=vals[1],ba=vals[2]))
                    for c in range(6):classes.append(dict(split=part,method=m,seed=s,K=k,cls=c,f1=100*cf[c],recall=100*cr[c]))
                    count+=len(yy)
    df=pd.DataFrame(rows);cdf=pd.DataFrame(classes)
    assert len(df)==comp['evaluations']
    df.to_csv(R/'reports/verified_raw.csv',index=False);cdf.to_csv(R/'reports/per_class.csv',index=False)
    # Average metrics of controls per support draw, without forming a prediction ensemble.
    random=df[df.method.isin(['random0','random1','random2'])].groupby(['split','seed','K'],as_index=False)[['f1','accuracy','ba']].mean()
    random['method']='random_mean';allrows=pd.concat([df,random],ignore_index=True)
    allrows.groupby(['split','method','K'])[['f1','accuracy','ba']].agg(['mean','std']).to_csv(R/'reports/verified_summary.csv')
    val=df[df.split=='validation']
    best=lambda methods:sorted(methods,key=lambda m:(-val[(val.method==m)&(val.K==16)].f1.mean(),m))[0]
    assert best(proto['windows'])==lock['best_window'] and best(proto['depths'])==lock['best_depth']
    for path in (R/'predictions').glob('*_test.npz'):assert path.stat().st_mtime>=lock['locked_at']
    contrasts=[];delta=[]
    for part in ['validation','test']:
        for k in KS:
            a=allrows[(allrows.split==part)&(allrows.method==PRIMARY)&(allrows.K==k)].sort_values('seed')
            for reference in REFS:
                bb=allrows[(allrows.split==part)&(allrows.method==reference)&(allrows.K==k)].sort_values('seed')
                d=a.f1.to_numpy()-bb.f1.to_numpy();delta.append(d)
                margin=stats.t.ppf(.975,19)*d.std(ddof=1)/np.sqrt(20)
                contrasts.append(dict(split=part,K=k,reference=reference,gain=float(d.mean()),ci_low=d.mean()-margin,ci_high=d.mean()+margin,positive=int((d>0).sum()),p_t=float(stats.ttest_1samp(d,0).pvalue),accuracy_gain=float((a.accuracy.to_numpy()-bb.accuracy.to_numpy()).mean())))
    ds=np.stack(delta,axis=1);observed=abs(ds.sum(0));hits=np.zeros(ds.shape[1],np.int64)
    for start in range(0,2**20,32768):
        bits=((np.arange(start,start+32768,dtype=np.uint32)[:,None]>>np.arange(20,dtype=np.uint32))&1)
        signs=bits.astype(np.float64)*2-1
        hits+=(abs(signs@ds)>=observed[None]-1e-10).sum(0)
    cp=pd.DataFrame(contrasts);cp['p_flip']=hits/2**20
    cp['p_t_holm']=np.nan;cp['p_flip_holm']=np.nan
    for part in ['validation','test']:
        for primary in [True,False]:
            mask=(cp.split==part)&((cp.K==16) if primary else (cp.K!=16))
            assert mask.sum()==(9 if primary else 18)
            for col in ['p_t','p_flip']:cp.loc[mask,col+'_holm']=holm(cp.loc[mask,col].to_numpy())
    cp.to_csv(R/'reports/paired_statistics.csv',index=False)
    audits=[]
    for path in (R/'checks').glob('extraction_*.json'):
        x=read(path);assert x['before']==x['after'] and x['neural_updates']==0
        for row in x['energy_checks']:
            if 'projection_relative_error' in row:assert row['projection_relative_error']<1e-6
            for key,value in row.items():
                if key.endswith('energy_relative_error'):assert value<1e-5
        audits.append(dict(file=path.name,checks=len(x['checks']),energy_checks=len(x['energy_checks'])))
    diag=pd.read_csv(R/'reports/native_layer_diagnostics_raw.csv').groupby(['view','block']).sum(numeric_only=True)
    for key in ['common_energy','update_ratio','pair_cosine']:diag[key]=diag[key+'_sum']/diag.n
    diag[['common_energy','update_ratio','pair_cosine']].to_csv(R/'reports/native_layer_diagnostics.csv')
    formula=read(R/'checks/numpy_formula_audit.json');assert formula['passed']
    receipt=dict(passed=True,evaluations=len(df),predictions_checked=count,class_records=len(cdf),metric_max_error=err,fusion_error=ferr,selection_verified=True,weights_unchanged=True,neural_updates=0,audits=audits,numpy_formula_audit=True,scope='Same-agent independent metric computation; exploratory, not external peer review')
    dump('verification.json',receipt)
    draw_plot(val,proto)
    text=['# DINOv3后层更新校正：机制、位置与深度实验','',
      '结论：保留第9–12块作为当前K16主设置有实验依据；其验证均值在所测同长度窗口和末端深度中最高。后层校正优于原版、TR、同能量随机方向均值及仅最终读出校正，但未可靠胜过分层归一化或整体更新缩小。patch错配也没有破坏收益，因此精确patch对应并非已证实的必要机制。',
      '',
      '全部采用相同20组支持样本、K=1/4/16与固定验证/测试各5013条。K16每个分类器使用96条标注记录。神经梯度更新0次；每个改变后的表示重新拟合类别PCA。原版/TR/既有公共更新抑制/分层归一化/固定缩小沿用已核验的对应缓存与分数，其余为本轮新增。',
      '', '## 为什么先选第9–12块','',
      '原分类器恰好对第9–12块的原始patch输出求平均，再L2归一化。上一轮选择在这四个末端块校正，是与既有读出对齐、限制改动范围的工程起点；并非文献证明这些块必然最优。它同时改变深层表征和后续块的输入，原生RoPE/QKV和预训练权重保留。',
      '本轮把问题拆成：同样改四块时位置是否重要；固定末端时深度是否重要；同样扰动能量下公共方向是否优于其他方向与读出处理。所有位置比较都固定读出第9–12块，因此结论仍依赖该读出，不能推广到任意DINOv3任务。',
      '', '## 连续四块窗口：20组验证集','',table(val,proto['windows']),
      '', '## 末端深度：20组验证集','',table(val,proto['depths']),
      '',f'按运行前规定的K16验证均值选择：四块窗口={name(lock["best_window"])}；末端深度={name(lock["best_depth"])}。选择锁先于本轮测试评分，不根据测试重选。其他位置只报告验证结果。',
      '', '这里比较的是预设主终点K16的均值，不能改写成每个K都最优：本轮7–12块在验证K1/K4的均值高于9–12块。9–12与其他末端范围的均值差较小时，也不能仅凭排序宣称统计上唯一最优。',
      '', '## 机制与强对照：20组测试集','',table(allrows[allrows.split=='test'],comp['test_methods']+['random_mean']),
      '', '随机A/B/C使用不同但事前固定的方向；均值行是每组支持条件下三个指标的均值，不是预测集成，也不是60个独立支持组。除“仅最终读出”外，同能量指各模型自己当前输入状态下，每条记录、每块的校正Frobenius范数匹配；不等于跨分支最终输出扰动完全相同。仅最终读出控制依赖额外内部运行来匹配最终能量，只用于机制诊断。',
      '', '## K16主机制比较：公共更新抑制9–12减去对照','',
      '| 对照 | 测试F1增益/百分点 | 未校正95%CI | 正向组数 | Holm t p | Holm sign-flip p |','|---|---:|---:|---:|---:|---:|']
    for _,x in cp[(cp.split=='test')&(cp.K==16)].iterrows():
        text.append(f'| {name(x.reference)} | {x.gain:+.3f} | [{x.ci_low:+.3f}, {x.ci_high:+.3f}] | {x.positive}/20 | {x.p_t_holm:.4g} | {x.p_flip_holm:.4g} |')
    text+=['','K16的9项主比较各分区做Holm校正；K1/K4的18项为单独次要族，详见paired_statistics.csv。sign-flip枚举2^20符号。此处为既有探索后的条件性稳定性检验，即使校正p较小，也不消除历史筛选、共享查询和采集分组缺失的限制。',
      '', '## 审稿表述边界','',
      '- 不能把9–12写成理论上唯一正确的位置；应说明设计起点、完整位置敏感性和实际验证选择。如果其他位置更好，如实报告，并以验证选择结果定义后续候选。',
      '- 同能量随机、整体缩小、patch错配和读出控制用于区分方向、幅度、对应关系与内部传播。若某控制相当或更强，就不能把收益唯一归因于公共方向抑制。',
      '- native_layer_diagnostics.csv记录公共投影能量占比、更新/状态范数比和patch更新平均余弦。共同方向也可能包含有效类别信息，不能称为已识别的物理噪声；几何相关性不等于物理因果。',
      '- 原版最后一块共同方向投影占更新平方范数的均值约98.51%（STFT）/98.71%（reshape），故该块的方向抑制与整体缩小天然接近。前两块的共同方向比例也很高，不能用“存在共同方向”单独推出只应校正末端。',
      '- 改变早期块会自然影响更多后续块；四块窗口控制改动块数，并未使累计输出扰动相同。深度实验也不控制总改动次数。',
      '- 分层归一化是保留骨干的强对照；尚未将其与内部校正组合。本轮固定alpha=.25，未证明该强度最优，未补未知事件或独立数据集验证。',
      '- 这些是可检验的冻结推理适配，不是重新预训练DINOv3，也不能仅凭提升宣布全新基础模型或保证发表。',
      '', '## 核验与文件','',f'复算{len(df)}次评价、{count:,}个预测和{len(cdf)}项类别记录，指标最大差值{err:.3g}。权重摘要不变；恒等回归、完整前向/缓存一致性、能量与投影公式检查通过。这是同一代理另写程序复算，不是外部同行独立终审。',
      f'主流程用时{comp["seconds"]:.1f}秒；包含特征缓存和统计拟合，不作为部署资源基准。',
      'protocol.md与protocol.json为运行前规则；selection_lock.json为层位选择；reports/包含逐组、逐类、配对统计；predictions/包含分数和预测；figures/包含验证集位置/深度图。数据保持私有，现有Word论文未改。']
    text+=['','## 可用于回答审稿人的要点','',
      '“我们最初将校正限制在最后四个Transformer块，以与既有多层读出保持一致并限制干预范围。随后固定校正强度、支持集及读出，在验证集上比较全部九个连续四块窗口和六种末端深度。第9–12块在预设K16 Macro-F1指标上获得最高均值，因此保留该配置；该结果是当前协议下的经验选择，而非普遍最优性定理。K1/K4下后六块均值更高，亦在敏感性分析中报告。”',
      '', '机制主张应限于“有选择地减弱后层更新，在当前数据与冻结模型上比随机等幅扰动、反向增强和纯最终读出修正更有效”。对整体缩小、分层归一化及patch错配的差异不足以证明独有优势，不将无显著差异解释成等效。下一步若继续研究，应围绕整体更新尺度与公共分量的区别设计方法，而不是忽略强对照。']
    (R/'实验结果报告.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    artifact_paths=[R/'run_study.py',R/'verify_report.py',R/'audit_controls.py',R/'protocol.md',R/'protocol.json',R/'selection_lock.json',R/'实验结果报告.md',R/'figures/placement_depth.png']
    dump('artifact_manifest.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in artifact_paths})
    dump('completion.json',dict(computation=comp,verification=receipt,report='实验结果报告.md'))
    print(json.dumps(receipt,ensure_ascii=False));print(cp[(cp.split=='test')&(cp.K==16)].to_string(index=False))

def draw_plot(val,proto):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=R/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(11,4.1),constrained_layout=True)
    for ax,methods,title in zip(axes,[proto['windows'],proto['depths']],['(a) Position: four consecutive blocks','(b) Depth: trailing blocks']):
        labels=[];means=[];errs=[]
        for m in methods:
            a,z=map(int,m.split('_')[1:]);labels.append(f'{a}–{z}')
            target=val[(val.method==m)&(val.K==16)].sort_values('seed').f1.to_numpy()
            base=val[(val.method=='native')&(val.K==16)].sort_values('seed').f1.to_numpy()
            d=target-base;means.append(d.mean());errs.append(stats.t.ppf(.975,19)*d.std(ddof=1)/np.sqrt(20))
        ax.axhline(0,color='#888888',lw=.8,ls='--')
        ax.errorbar(np.arange(len(means)),means,yerr=errs,fmt='o-',lw=1.4,ms=5,color='#2675A5',capsize=3)
        idx=methods.index(PRIMARY);ax.scatter([idx],[means[idx]],color='#D77832',zorder=5,s=50,label='Original 9–12 choice')
        ax.set_xticks(range(len(labels)),labels,rotation=35);ax.set_xlabel('Corrected transformer blocks (one-based)')
        ax.set_ylabel('Macro-F1 gain over native (percentage points)');ax.set_title(title,loc='left',fontsize=11)
        ax.grid(axis='y',alpha=.15);ax.legend(frameon=False,fontsize=8)
    fig.suptitle('Validation only · K=16 · 20 matched support draws · 95% unadjusted paired intervals',fontsize=10)
    for ext in ['png','pdf','svg']:fig.savefig(folder/f'placement_depth.{ext}',dpi=220)
    plt.close(fig)
if __name__=='__main__':main()
