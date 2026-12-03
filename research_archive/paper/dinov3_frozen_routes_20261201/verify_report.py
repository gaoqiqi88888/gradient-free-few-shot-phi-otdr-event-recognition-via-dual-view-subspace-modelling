"""Recompute results from saved predictions without the experiment's metric functions."""
from pathlib import Path
import json, hashlib, time
import numpy as np
import pandas as pd
from scipy import stats
R=Path(__file__).resolve().parent
BASE=R.parent/'dinov2_dinov3_tr20_20261201_1753'
LABELS=np.load('C:/Users/rong/方案二_组合2/data_and_results/norm_dataset_6class/labels.npy')
SPLITS=np.load('C:/Users/rong/方案二_组合2/data_and_results/fair_split_indices.npz')
KS=[1,4,16]
NAMES={
 'native':'原版DINOv3','tr':'DINOv3＋TR',
 'csa_mean_l1':'相关性注意力：末层全替换','csa_blend_l1':'相关性注意力：末层25%混合','csa_mean_l4':'相关性注意力：后四层全替换',
 'entmax_l1':'entmax：末层全替换','entmax_blend_l1':'entmax：末层25%混合','entmax_blend_l4':'entmax：后四层25%混合',
 'temp080_l1':'温度0.8（对照）','temp125_l1':'温度1.25（对照）',
 'update25_l1':'公共更新抑制：末层25%','update25_l4':'公共更新抑制：后四层25%',
 'shrink25_l1':'整体更新缩小25%：末层（对照）','shrink25_l4':'整体更新缩小25%：后四层（追加对照）','register_half_l1':'prefix向patch广播减半：末层','register_half_l4':'prefix向patch广播减半：后四层',
 'layer_scores':'四层分别建模、平均距离','norm_mean':'四层分别归一化后平均特征','last_layer':'仅最后一层特征'}
def dump(n,o):(R/n).write_text(json.dumps(o,indent=2,ensure_ascii=False),encoding='utf-8')
def metrics(cm):
    tp=np.diag(cm); row=cm.sum(1);col=cm.sum(0)
    f=np.divide(2*tp,row+col,out=np.zeros(6),where=(row+col)>0)
    rec=np.divide(tp,row,out=np.zeros(6),where=row>0)
    return np.array([100*f.mean(),100*tp.sum()/cm.sum(),100*rec.mean()]),f,rec
def table(df):
    g=df.groupby(['method','K']).agg(f1=('f1','mean'),sd=('f1','std'),acc=('accuracy','mean'))
    rows=['| 方法 | K=1 F1 | K=4 F1 | K=16 F1 | K=16 Accuracy |','|---|---:|---:|---:|---:|']
    methods=list(dict.fromkeys(df.method))
    for m in methods:
        f=['%.3f ± %.3f'%(g.loc[(m,k),'f1'],g.loc[(m,k),'sd']) for k in KS]
        rows.append('| '+NAMES[m]+' | '+' | '.join(f)+' | %.3f |'%g.loc[(m,16),'acc'])
    return '\n'.join(rows)
def main():
    comp=json.loads((R/'computation_complete.json').read_text(encoding='utf-8'))
    lock=json.loads((R/'selection_lock.json').read_text(encoding='utf-8'))
    protocol=json.loads((R/'protocol.json').read_text(encoding='utf-8'))
    assert protocol['support_ids']==json.loads((BASE/'protocol.json').read_text(encoding='utf-8'))['support_ids']
    train=set(SPLITS['train'].tolist())
    for s in range(20):
        for k in KS:
            si=np.array(protocol['support_ids'][f'{s}_{k}'])
            assert len(si)==len(np.unique(si))==6*k and set(si.tolist())<=train
            assert np.array_equal(np.bincount(LABELS[si].astype(int),minlength=6),np.full(6,k))
    groups={5:range(5),20:range(20)}
    rows=[];classes=[];counts=0;maxerr=0.;scoreerr=0.
    for path in sorted((R/'predictions').glob('*.npz')):
        z=np.load(path);method,part,n=path.stem.rsplit('_',2);n=int(n)
        y=z['query_labels'];ix=z['query_indices'];scores=z['scores'];pred=z['predictions']
        assert np.array_equal(y,LABELS[ix]) and np.array_equal(ix,SPLITS[part])
        assert pred.shape==(n,3,5013) and scores.shape==(n,3,5013,6)
        assert np.array_equal(z['shots'],KS) and np.array_equal(z['seeds'],np.arange(n))
        assert np.array_equal(pred,scores.argmin(-1)) and np.isfinite(scores).all()
        def viewscore(view):
            if method in ['native','tr']:
                tag='dinov3_tr' if method=='tr' else 'dinov3'
                zz=np.load(BASE/'scores'/f'{tag}_{part}_{view}.npz')
                return zz['scores'][:n,[0,2,4]]
            kinds=[f'layer{i}' for i in range(8,12)] if method=='layer_scores' else ['layer11' if method=='last_layer' else method]
            ss=[np.load(R/'scores'/f'{k}_{part}_{view}_{n}.npz')['scores'] for k in kinds]
            return sum(ss)/len(ss)
        recomposed=(2*viewscore('log_stft')+viewscore('reshape64'))/3
        e=float(abs(recomposed-scores).max());scoreerr=max(scoreerr,e);assert e<2e-7
        raw=pd.read_csv(R/'reports'/f'raw_{part}_{n}.csv')
        for s in range(n):
            for j,k in enumerate(KS):
                cm=np.bincount(y.astype(int)*6+pred[s,j],minlength=36).reshape(6,6)
                vals,cf,cr=metrics(cm)
                ref=raw[(raw.method==method)&(raw.seed==s)&(raw.K==k)][['f1','accuracy','ba']].to_numpy()[0]
                e=float(abs(vals-ref).max());maxerr=max(maxerr,e);assert e<1e-10
                rows.append(dict(method=method,split=part,groups=n,seed=s,K=k,f1=vals[0],accuracy=vals[1],ba=vals[2]))
                for c in range(6):classes.append(dict(method=method,split=part,groups=n,seed=s,K=k,cls=c,f1=100*cf[c],recall=100*cr[c],support=int(cm[c].sum())))
                counts+=len(y)
    df=pd.DataFrame(rows);cdf=pd.DataFrame(classes)
    df.to_csv(R/'reports/verified_raw.csv',index=False);cdf.to_csv(R/'reports/per_class.csv',index=False)
    df.groupby(['split','groups','method','K'])[['f1','accuracy','ba']].agg(['mean','std']).to_csv(R/'reports/verified_summary.csv')
    paired=[]
    for part in ['validation','test']:
        for m in lock['winners']:
            for ref in ['native','tr','shrink25_l4']:
                for k in KS:
                    a=df[(df.split==part)&(df.groups==20)&(df.method==m)&(df.K==k)].sort_values('seed')
                    z=df[(df.split==part)&(df.groups==20)&(df.method==ref)&(df.K==k)].sort_values('seed')
                    d=a.f1.to_numpy()-z.f1.to_numpy()
                    margin=stats.t.ppf(.975,19)*d.std(ddof=1)/np.sqrt(20)
                    paired.append(dict(split=part,method=m,reference=ref,K=k,gain=d.mean(),ci_low=d.mean()-margin,ci_high=d.mean()+margin,positive=int((d>0).sum()),n=20,accuracy_gain=(a.accuracy.to_numpy()-z.accuracy.to_numpy()).mean()))
    pd.DataFrame(paired).to_csv(R/'reports/paired_descriptive.csv',index=False)
    # Re-evaluate the actual selection rule, not only the winner's reported mean.
    pilot=df[(df.groups==5)&(df.split=='validation')]
    eligible=[]
    for rec in lock['records']:
        gains={};pos=None
        for k in KS:
            aa=pilot[(pilot.method==rec['method'])&(pilot.K==k)].sort_values('seed').f1.to_numpy()
            bb=pilot[(pilot.method=='native')&(pilot.K==k)].sort_values('seed').f1.to_numpy()
            gains[k]=(aa-bb).mean()
            assert abs(gains[k]-rec['gain'][str(k)])<1e-10
            if k==16:pos=int(((aa-bb)>0).sum())
        ok=gains[16]>=.2 and pos>=4 and min(gains[1],gains[4])>=-.5 and not rec['method'].startswith(('temp','shrink'))
        assert bool(ok)==rec['eligible'] and pos==rec['positive16']
        if ok:eligible.append(rec)
    selected=[]
    for family in ['internal','readout']:
        rr=[r for r in eligible if r['family']==family]
        if rr:selected.append(sorted(rr,key=lambda x:(-x['gain']['16'],x['method']))[0]['method'])
    assert selected==lock['winners']
    for p in (R/'checks').glob('extraction_*.json'):
        check=json.loads(p.read_text());assert check['weight_before']==check['weight_after']
        assert check['neural_updates']==0 and check['trainable_parameters']==0
    for p in (R/'checks').glob('extract_*_test_*.json'):
        assert p.stat().st_mtime>=lock['locked_at']
    receipt=dict(passed=True,evaluations=len(df),predictions_checked=counts,class_metrics=len(cdf),metric_max_error=maxerr,fusion_max_error=scoreerr,selection_recomputed=True,weights_unchanged=True,neural_updates=0,review_scope='Separate computation script by same agent, not external peer review')
    formula=json.loads((R/'checks/independent_formula_audit.json').read_text())
    assert formula['passed']
    receipt['formula_audit_passed']=True
    dump('verification.json',receipt)
    text=['# DINOv3零梯度改进：本轮实际测试报告','',
      '使用私有六分类Φ-OTDR数据，原STFT128＋reshape视图、2:1距离融合、DINOv3-S/16。没有修改现有论文或上传数据。初筛13项内部设置＋3项读出设置，以原版与TR为参照，共18项；初筛后追加一个后四层整体更新缩小对照，共19项不同设置。神经梯度更新为0；每类PCA仍使用K条支持记录拟合。',
      '', '## 五组验证集初筛：全部设置','',table(pilot),'',
      '主筛选端点预设为K16 Macro-F1，门槛：提升≥0.2个百分点、≥4/5组提升、K1/K4下降均不超过0.5个百分点。每个大类最多选1个，温度与整体缩小只作对照。名单先于新测试提取锁定。',
      '', '锁定跟进：'+('、'.join(NAMES[m] for m in selected) if selected else '没有候选达到预设门槛；未新评估测试集。')+'。',
      '', '初筛后追加shrink25_l4，匹配最佳内部候选的改动深度。control_protocol.md和control_lock.json记录追加时点；当时未读取新候选测试分数，但部分测试计算已经启动，不能将此说成初始预注册。原候选选择不变。整体缩小与投影抑制的扰动能量不同，因此这一项仍不足以完成因果隔离。']
    if selected:
        for part,title in [('validation','20组验证集'),('test','20组测试集')]:
            text+=['','## '+title,'',table(df[(df.groups==20)&(df.split==part)])]
        text+=['','## 当前判断与建议','',
          '本轮优先跟进后四层公共更新抑制：它确实修改DINOv3内部块输出，全部预训练权重不变。对每层patch更新计算平均方向，再削弱各patch更新沿该方向的分量；并没有修改Q/K/V或训练新注意力。K16测试Macro-F1相对原版提高0.443个百分点、相对TR提高0.421个百分点；两项比较均18/20组为正，K1/K4也有正向均值。',
          '但整体更新缩小对照也达到94.275%，与公共方向抑制94.349%只差0.074个百分点，描述性配对区间跨0。现有证据更支持“后层更新强度/方向值得研究”，还不足以认定公共方向去除具有特异优势；不应立即命名为已经成立的新基础模型。',
          '分层归一化读出在K1/K4更强，是计算结构简单的备选，但属于读出调整；它没有改变DINOv3内部网络。当前未组合两条候选，因此不声称组合一定叠加增益。',
          '相关性注意力在初筛三个设置的K16均退步；entmax末层全替换改善K1却损害K4/K16，不宜据此作为通用主模型。prefix广播和温度设置收益较小。完整负结果保留在初筛表。',
          '下一步优先固定候选做同能量随机方向、同深度整体缩小、仅最终读出修正的机制对照，再用事前固定的新支持抽样检验；不能将同数据新支持抽样称为独立采集验证。补测前不把“抑制公共方向能去除噪声”写成已经证实的物理机制。']
        text+=['','## 测试集配对变化（20组）','','| 候选 | 参照 | K | F1增益/百分点 | 描述性95%CI | 提升组数 |','|---|---|---:|---:|---:|---:|']
        for r in paired:
            if r['split']=='test':text.append('| %s | %s | %d | %+.3f | [%+.3f, %+.3f] | %d/20 |'%(NAMES[r['method']],NAMES[r['reference']],r['K'],r['gain'],r['ci_low'],r['ci_high'],r['positive']))
    text+=['','## 文献与解释边界','',
      '- 相关性注意力借鉴SCLIP（ECCV2024方向；原文入口 https://arxiv.org/abs/2312.01597 ），原任务为CLIP语义分割。此处保留DINOv3 RoPE、全部prefix，并用平均/混合控制幅度，是本地适配，不是原文完整复现。本轮未新在线核实其发表信息。',
      '- entmax借鉴Vision Transformers Need Better Token Interaction（2026预印本，https://arxiv.org/abs/2605.23868 ）。原论文训练DINOv1，本轮仅做冻结替换；不能把其原始训练收益称为免训练证据。',
      '- 公共更新抑制由本地存档的Block Recurrent Dynamics in Vision Transformers（ICLR2026）摘要启发；原Raptor要训练，当前固定投影抑制是启发式。prefix广播减弱与温度调整属于机制探针，不包装为顶刊现成算法。',
      '- 分层建模是输出与分类器的改进，未修改DINOv3内部权重或前向。四套PCA带来更多状态与评分开销，不能冒称免费加速。',
      '- 上述家族在DINOv2上已有相关探索；本轮是在DINOv3和统一协议下迁移与检验，不能据此声称方法首创。',
      '- 20组包含初筛的5组，并复用固定查询；置信区间为支持抽样条件下的描述性区间，未校正筛选偏差，不据此主张确认性显著性或独立场景泛化。历史测试多次参与开发，不能恢复成未接触测试集。',
      '- 本轮不含新采集数据、未知事件评估、端到端资源基准，也未同步Zotero。原始结果、全部失败设置和脚本均保留。',
      '', '## 复算与运行','',
      f'复算{len(df)}次评价、{counts:,}个预测、{len(cdf)}项类别记录；指标最大误差{maxerr:.3g}，融合分数最大误差{scoreerr:.3g}。选择规则复算一致；权重前后摘要一致。另写脚本复算不等于外部独立终审。',
      f'主流程用时{comp["seconds"]:.1f}秒，另有追加控制运行（详见controls_complete.json）；包含缓存、PCA拟合、评分和文件写入，不是部署推理时间。',
      '', '复现：先run_routes.py，后verify_report.py。protocol.md记录运行前规则，selection_lock.json记录选择，reports/保存全部统计，predictions/保存逐样本分数与预测。']
    (R/'实验结果报告.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    dump('completion.json',dict(computation=comp,verification=receipt,report='实验结果报告.md'))
    print(json.dumps(receipt,ensure_ascii=False));print(pd.DataFrame(paired).to_string(index=False))
if __name__=='__main__':main()
