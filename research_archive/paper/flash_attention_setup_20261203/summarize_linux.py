from pathlib import Path
import json,hashlib
import numpy as np
R=Path(__file__).resolve().parent
def read(n):return json.loads((R/n).read_text(encoding='utf-8'))
rows=read('linux_results.json');times=read('linux_timings.json');protocol=read('linux_protocol.json')
assert read('linux_checks.json')['complete'] and len(rows)==6 and len(times)==12
summary=[]
for backend in ['efficient','flash']:
    rr=[r for r in rows if r['backend']==backend]
    obj={'backend':backend}
    for key in ['accuracy_percent','macro_f1_percent']:
        val=[r[key] for r in rr];obj[key]=float(np.mean(val));obj[key+'_sd']=float(np.std(val,ddof=1))
    for mode in ['eager','graph']:
        val=[t['median_ms'] for t in times if t['name']==backend+'_'+mode]
        obj[mode+'_ms']=float(np.mean(val));obj[mode+'_round_sd_ms']=float(np.std(val,ddof=1))
    summary.append(obj)
for seed in range(3):
    pairs=[]
    for backend in ['efficient','flash']:
        z=np.load(R/f'private_linux_{backend}_seed{seed}.npz')
        assert len(z['labels'])==5013 and not np.intersect1d(z['query_ids'],z['support_ids']).size
        cm=np.bincount(z['labels']*6+z['predictions'],minlength=36).reshape(6,6)
        row=next(r for r in rows if r['seed']==seed and r['backend']==backend)
        assert np.array_equal(cm,row['confusion_matrix'])
        assert np.array_equal(z['scores'].argmin(1),z['predictions'])
        pairs.append(z['support_ids'])
    assert np.array_equal(*pairs)
delta={k:summary[1][k]-summary[0][k] for k in ['accuracy_percent','macro_f1_percent']}
speed={mode:summary[0][mode+'_ms']/summary[1][mode+'_ms'] for mode in ['eager','graph']}
out={'summary':summary,'flash_minus_efficient_pp':delta,'speedup':speed,'protocol':protocol,
    'checks':read('linux_checks.json'),'shared_state_check':read('linux_shared_state_check.json'),
    'files_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('*.py')}}
(R/'linux_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# WSL FlashAttention安装与LUC-DINO测试','',
'结论：安装及实际内核调用成功，但当前短序列、单信号场景未测得FlashAttention加速。保留原efficient SDPA＋CUDA Graph部署方案；Linux Flash环境可用于后续其他任务，不替换论文主模型。',
'',
'已安装独立Linux环境 `/home/rong/venvs/luc-flash-20261203`。Windows虚拟机平台已启用并经重启生效；原Windows Python环境、论文与公开仓库未修改。',
'',f"PyTorch {protocol['torch']}，CUDA {protocol['cuda']}。Flash支持经强制SDPA调用及实际LUC-DINO profiler核验，不只是检查开关。无需第三方flash-attn包。",
'','## 配对验证','',
'同一WSL环境、同一RTX4090 cuda:1、6主机线程；固定192像素，双视图同信号合批、评分向量化。保留全部12层及第9–12层LUC(gamma0.25)、2:1融合和末四层读出。K16、3组支持(draw0–2)，每组96条；每组全部5013条validation记录，无test调优。两后端使用相同支持ID及PCA随机种子，分别提取支持特征拟合分类器，无神经梯度更新。',
'',
'Accuracy/F1为三个支持组均值±样本标准差。耗时为三轮交错测试中位数的均值±样本标准差，每轮120次、预热10次，12条固定信号轮换。包含RAM原始信号→视图→编码→评分→CPU输出，排除数据采集、磁盘读入、模型加载、支持拟合、图捕获与预热。',
'','|后端|Accuracy (%)|Macro-F1 (%)|普通执行(ms)|CUDA Graph(ms)|','|---|---:|---:|---:|---:|']
for s in summary:
    lines.append(f"|{s['backend']}|{s['accuracy_percent']:.3f} ± {s['accuracy_percent_sd']:.3f}|{s['macro_f1_percent']:.3f} ± {s['macro_f1_percent_sd']:.3f}|{s['eager_ms']:.3f} ± {s['eager_round_sd_ms']:.3f}|{s['graph_ms']:.3f} ± {s['graph_round_sd_ms']:.3f}|")
lines+=['',f"Flash相比efficient：Accuracy变化{delta['accuracy_percent']:+.4f}个百分点，Macro-F1变化{delta['macro_f1_percent']:+.4f}个百分点。普通执行加速{speed['eager']:.3f}倍；CUDA Graph执行加速{speed['graph']:.3f}倍。",'',
'## 实际内核','',json.dumps(protocol['kernels'],ensure_ascii=False,indent=2),'',
'## 预测一致性','',
'分别拟合分类器后的Flash/efficient预测一致数：'+', '.join(f"draw{r['seed']}: {r['agreement_with_efficient']}/5013" for r in rows if r['backend']=='flash')+'。',
'',
'另在draw0固定efficient分类状态，只更换推理后端，结果：',json.dumps(read('linux_shared_state_check.json'),ensure_ascii=False,indent=2),'',
'## 边界','',
'本轮仅为K16、3组验证集快速实验，不能替代20组论文测试，也不证明任意输入严格等价。改变浮点内核可能改变边界样本；拟合PCA属于解析计算，不是神经训练。当前权重摘要前后相同、无梯度。',
'',
'Windows历史约2.26ms的图执行结果不是与本轮Flash唯一变量配对，操作系统、Python版本及运行时环境不同，不能把跨环境加速全部归因于Flash。应以本表同WSL的efficient与Flash对照为准。未测内存或功耗优势。',
'',
'详细配置linux_protocol.json；逐组结果linux_results.json；逐条预测private_linux_*.npz；计时linux_timings.json。所有私有结果与数据保留本地。启动验证脚本为verify_flash.py，配对测试脚本为benchmark_linux.py。']
(R/'FlashAttention安装与测试报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'summary':summary,'delta':delta,'speedup':speed},ensure_ascii=False,indent=2))
