"""Independently recompute metrics from saved predictions and scores; no runner import."""
from pathlib import Path
import json, time, hashlib
import numpy as np
import pandas as pd
from scipy import stats
import torch
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parent
P=R.parent
NAMES={'dinov2':'DINOv2-S/14','dinov2_tr':'DINOv2-S/14 + TR','dinov3':'DINOv3-S/16','dinov3_tr':'DINOv3-S/16 + TR'}
KS=[1,2,4,8,16]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def adjust(p):
    order=np.argsort(p); adjusted=np.empty(len(p));last=0.
    for rank,i in enumerate(order):
        last=max(last,min(1.,(len(p)-rank)*p[i]));adjusted[i]=last
    return adjusted

def main():
    assert (R/'computation_complete.json').exists()
    protocol=json.loads((R/'protocol.json').read_text(encoding='utf-8'))
    raw=pd.read_csv(R/'reports/raw.csv'); summary=pd.read_csv(R/'reports/summary.csv')
    pc=pd.read_csv(R/'reports/per_class_raw.csv');paired=pd.read_csv(R/'reports/paired.csv')
    provenance=json.loads((R/'score_provenance.json').read_text(encoding='utf-8'))
    labels=np.load(protocol['data']['labels']);split=np.load(protocol['data']['split'])
    assert raw.shape[0]==800 and summary.shape[0]==40 and pc.shape[0]==4800 and paired.shape[0]==50
    assert not raw.duplicated(['split','method','seed','shot']).any()
    for entry in provenance: assert sha(entry['path'])==entry['sha256']
    records=[];prediction_count=0;max_error=0.; explicit_errors=[];orthogonality_errors=[]
    for partition in ['validation','test']:
        with np.load(R/'predictions'/f'{partition}.npz') as z:
            y=z['query_labels'];assert np.array_equal(z['query_indices'],split[partition]) and np.array_equal(y,labels[split[partition]])
            for method in NAMES:
                scores=[]
                for view in ['log_stft','reshape64']:
                    src=next(e for e in provenance if (e['method'],e['split'],e['view'])==(method,partition,view))
                    with np.load(src['path']) as s:scores.append(s['scores'].copy())
                predictions=np.argmin((2*scores[0]+scores[1])/3,axis=3)
                assert np.array_equal(predictions,z[method]);prediction_count+=predictions.size
                for seed in range(20):
                    for ki,k in enumerate(KS):
                        pred=predictions[seed,ki]
                        cm=np.zeros((6,6),np.int64);np.add.at(cm,(y,pred),1)
                        tp=np.diag(cm); f=200*tp/(cm.sum(0)+cm.sum(1)); rec=100*tp/cm.sum(1)
                        vals=dict(macro_f1=f.mean(),accuracy=100*tp.sum()/len(y),balanced_accuracy=rec.mean())
                        row=raw[(raw.split==partition)&(raw.method==method)&(raw.seed==seed)&(raw.shot==k)].iloc[0]
                        for key,value in vals.items():max_error=max(max_error,abs(value-row[key]));assert abs(value-row[key])<1e-10
                        cl=pc[(pc.split==partition)&(pc.method==method)&(pc.seed==seed)&(pc.shot==k)].set_index('cls')
                        for ci,name in enumerate(protocol['data']['class_names']):
                            assert abs(cl.loc[name,'f1']-f[ci])<1e-10 and abs(cl.loc[name,'recall']-rec[ci])<1e-10
                        records.append(dict(split=partition,method=method,seed=seed,shot=k,**vals))
    independent=pd.DataFrame(records)
    for row in summary.itertuples():
        sub=independent[(independent.split==row.split)&(independent.method==row.method)&(independent.shot==row.shot)]
        assert len(sub)==20
        for metric in ['macro_f1','accuracy','balanced_accuracy']:
            assert abs(sub[metric].mean()-getattr(row,metric+'_mean'))<1e-10
            assert abs(sub[metric].std(ddof=1)-getattr(row,metric+'_sd'))<1e-10
    for (partition,family),group in paired.groupby(['split','family']):
        differences=[];raw_t=[]
        for row in group.itertuples():
            sub=independent[(independent.split==partition)&(independent.shot==row.shot)]
            vectors={m:sub[sub.method==m].sort_values('seed').macro_f1.to_numpy() for m in NAMES}
            v2,v2tr,v3,v3tr=[vectors[m] for m in NAMES]
            contrasts={'DINOv3 minus DINOv2':v3-v2,'TR within DINOv2':v2tr-v2,'TR within DINOv3':v3tr-v3,
                       'DINOv3+TR minus DINOv2+TR':v3tr-v2tr,'TR effect interaction (v3 minus v2)':v3tr-v3-v2tr+v2}
            d=contrasts[row.contrast];differences.append(d)
            margin=stats.t.ppf(.975,19)*d.std(ddof=1)/np.sqrt(20)
            assert abs(d.mean()-row.gain_pp)<1e-10
            assert abs(d.mean()-margin-row.ci_low)<1e-10 and abs(d.mean()+margin-row.ci_high)<1e-10
            pt=float(stats.ttest_1samp(d,0).pvalue);raw_t.append(pt)
            assert abs(pt-row.p_t)<1e-9
        diffs=np.stack(differences);count=np.zeros(len(group),np.int64);obs=np.abs(diffs.sum(1))
        with threadpool_limits(limits=2):
            for start in range(0,2**20,16384):
                masks=np.arange(start,start+16384,dtype=np.uint32)
                signs=np.column_stack([np.where((masks & (1<<bit))!=0,1.,-1.) for bit in range(20)])
                count+=(np.abs(signs@diffs.T)>=obs[None]-2e-11).sum(0)
        ps=count/(2**20)
        assert np.allclose(ps,group.p_sign_flip,rtol=0,atol=1e-12)
        assert np.allclose(adjust(raw_t),group.p_t_holm,rtol=0,atol=1e-9)
        assert np.allclose(adjust(ps),group.p_sign_flip_holm,rtol=0,atol=1e-12)
    # Independent explicit residual reconstruction on CPU from saved fitted bases.
    with threadpool_limits(limits=2):
        for method in ['dinov3','dinov3_tr']:
            for view in ['log_stft','reshape64']:
                q=np.array(np.load(R/'features'/f'{method}_test_{view}.npy',mmap_mode='r')[:3],np.float32)
                with np.load(R/'scores'/f'{method}_test_{view}.npz') as z:sc=z['scores']
                for ki in [0,4]:
                    states=torch.load(R/'models'/f'{method}_{view}_0_{KS[ki]}.pt',map_location='cpu',weights_only=True)
                    for cls,state in enumerate(states):
                        mu=state['mu'].numpy();u=state['u'].numpy();center=q-mu
                        explicit=np.linalg.norm(center-(center@u)@u.T,axis=-1).mean(-1)
                        error=float(np.max(np.abs(explicit-sc[0,ki,:3,cls])));assert error<2e-5
                        orth=float(np.max(np.abs(u.T@u-np.eye(u.shape[1]))))
                        # FP32 randomized SVD is approximate. Its residual identity is
                        # checked separately above against explicit reconstruction.
                        assert orth<1e-4
                        orthogonality_errors.append(orth)
                        explicit_errors.append(error)
    for name in ['dinov2_replay','dinov3_extraction']:
        check=json.loads((R/'checks'/f'{name}.json').read_text())
        assert check['weight_before']==check['weight_after']
    audit=dict(status='pass',evaluations_recomputed=800,predictions_reconstructed=prediction_count,
               per_class_rows_checked=4800,summary_rows_checked=40,paired_rows_checked=50,
               exact_signflip_recomputed=True,max_metric_error=max_error,explicit_residual_cases=len(explicit_errors),
               max_explicit_residual_error=max(explicit_errors),max_basis_orthogonality_error=max(orthogonality_errors),
               basis_orthogonality_tolerance=1e-4,weight_hashes_unchanged=True,neural_updates=0,
               independent_check='Separate verification script, no runner import; same agent, not external review.')
    (R/'verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    lines=['# DINOv2 / DINOv3：20组固定协议对照','',
      '私有六分类；固定训练/验证/测试划分23389/5013/5013。严格复用论文seed0–19的支持记录，K=1/2/4/8/16，每组共6/12/24/48/96条支持记录。',
      'log-STFT128hop32 + reshape64；原始末四层输出平均后token L2；原始PCA平均残差；STFT:reshape=2:1。全部模型冻结，零神经网络梯度更新。PCA仍是支持集统计拟合。',
      'DINOv2-S/14输入168px，DINOv3-S/16输入192px；均144个patch、384维。DINOv3保留原生RoPE及4个register，读出排除CLS/register；TR只在最后一块patch-patch logits添加强度1的时间来源偏置。',
      'DINOv2两配置复用已验证20组分支分数，并重算全部预测；DINOv3两配置新提取特征及拟合评分。总800次配置/支持组/K/分区评估，其中400次为已有DINOv2结果重算、400次为新增DINOv3评估。',
      '', '## 测试集Macro-F1（%，均值 ± 样本标准差）','',
      '|方法|K1|K2|K4|K8|K16|','|---|---:|---:|---:|---:|---:|']
    for m in NAMES:
        sub=summary[(summary.split=='test')&(summary.method==m)].set_index('shot')
        lines.append('|'+NAMES[m]+'|'+'|'.join(f'{sub.loc[k,"macro_f1_mean"]:.3f} ± {sub.loc[k,"macro_f1_sd"]:.3f}' for k in KS)+'|')
    lines+=['','## K16验证与测试','', '|方法|验证Macro-F1|测试Accuracy|测试Balanced accuracy|', '|---|---:|---:|---:|']
    for m in NAMES:
        val=summary[(summary.split=='validation')&(summary.method==m)&(summary.shot==16)].iloc[0]
        test=summary[(summary.split=='test')&(summary.method==m)&(summary.shot==16)].iloc[0]
        lines.append(f'|{NAMES[m]}|{val.macro_f1_mean:.3f} ± {val.macro_f1_sd:.3f}|{test.accuracy_mean:.3f} ± {test.accuracy_sd:.3f}|{test.balanced_accuracy_mean:.3f} ± {test.balanced_accuracy_sd:.3f}|')
    lines+=['','## 测试集K16配对比较','', '|比较|增益pp|未校正95%CI|改善组数|Holm t p|Holm sign-flip p|', '|---|---:|---|---:|---:|---:|']
    for row in paired[(paired.split=='test')&(paired.shot==16)].itertuples():
        lines.append(f'|{row.contrast}|{row.gain_pp:+.3f}|[{row.ci_low:.3f}, {row.ci_high:.3f}]|{row.positive_draws}/20|{row.p_t_holm:.6g}|{row.p_sign_flip_holm:.6g}|')
    lines+=['','K16五项比较组成主检验族；其余四个K的20项比较组成次检验族。各分区分别校正。完整验证结果和低K比较见reports/paired.csv。',
      '', '## 解读边界','',
      '本轮匹配支持记录、patch数、特征维度、读出及决策规则；预训练数据、patch大小、输入像素和模型内部位置机制仍不同，不能将结果解释为纯架构因果效应。',
      '20组是同一历史数据划分上的支持抽样，不是20次独立采集；测试集曾被反复查看。该比较属于固定配置的探索性扩展，无新的独立确认集。',
      '本轮仅比较六分类闭集识别，没有重新测量未知事件评分、推理延迟或显存。不能据此宣称某骨干在这些指标占优。',
      '不得将本轮结果与先前5组逐层归一化、尺度校准的筛查结果直接相减。无主模型自动替换，无论文修改。',
      '', '## 核验','',
      f'独立脚本重算800项分类指标、{prediction_count:,}个预测、4800项类别指标、40行汇总、50项配对统计与精确sign-flip检验；48个显式残差核验通过。DINOv2论文TR预测逐条一致，所有预训练权重前后摘要一致。']
    (R/'20组骨干对照报告.md').write_text('\n'.join(lines),encoding='utf-8')
    (R/'completion.json').write_text(json.dumps(dict(status='complete',finished_unix=time.time(),verification='pass',evaluations=800,neural_updates=0),indent=2),encoding='utf-8')
    print(json.dumps(audit),flush=True)
    print(summary[(summary.split=='test')].to_string(index=False),flush=True)
    print(paired[(paired.split=='test')&(paired.shot==16)].to_string(index=False),flush=True)

if __name__=='__main__':main()
