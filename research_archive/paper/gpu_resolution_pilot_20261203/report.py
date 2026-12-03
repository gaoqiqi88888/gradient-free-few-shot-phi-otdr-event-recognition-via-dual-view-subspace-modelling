"""Summarise measured pilot results, keeping unexecuted engines explicit."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
R=Path(__file__).resolve().parent
def read(name):return json.loads((R/name).read_text(encoding='utf-8'))
rows=read('results.json');times=read('confirmed_timings.json');checks=read('timing_checks.json')
assert len(rows)==9 and len(times)==12 and all(c['agreement']==5013 for c in checks)
assert read('checks.json')['weights_unchanged'] and read('checks.json')['no_gradients']
summary=[]
for size in [192,160,128]:
    rr=[r for r in rows if r['size']==size]
    tt=[t['median_ms'] for t in times if t['name']==f'{size}_default']
    a={'size':size,'patch_tokens':(size//16)**2,'support_draws':3,'validation_records_per_draw':5013,
       'latency_ms':float(np.mean(tt)),'latency_round_sd_ms':float(np.std(tt,ddof=1))}
    for k in ['accuracy_percent','macro_f1_percent','balanced_accuracy_percent']:
        vv=[r[k] for r in rr];a[k]=float(np.mean(vv));a[k+'_sd']=float(np.std(vv,ddof=1))
    a['per_class_recall_percent']=np.mean([r['per_class_recall_percent'] for r in rr],axis=0).tolist()
    summary.append(a)
base=summary[0]
for a in summary:
    a['accuracy_delta_pp']=a['accuracy_percent']-base['accuracy_percent']
    a['macro_f1_delta_pp']=a['macro_f1_percent']-base['macro_f1_percent']
    a['speedup']=base['latency_ms']/a['latency_ms']
    a['latency_reduction_percent']=100*(1-a['latency_ms']/base['latency_ms'])
    a['paired_draw_deltas']=[{'seed':seed,**{k:next(r[k] for r in rows if r['size']==a['size'] and r['support_seed']==seed)-next(r[k] for r in rows if r['size']==192 and r['support_seed']==seed) for k in ['accuracy_percent','macro_f1_percent']}} for seed in range(3)]
cudnn=[t['median_ms'] for t in times if t['name']=='192_cudnn']
engine={'tensorrt_status':'NOT_TESTED','reason':'Compatible bindings found, but NVIDIA runtime wheel is 1958MB; direct binary download remained at 262144 bytes for about two minutes. Installer stopped for this quick pilot; no inference result or claimed speedup.',
        'script_status':'test_tensorrt.py is prepared but unexecuted/unvalidated',
        'flash_attention_status':'unavailable in installed PyTorch build',
        'default_sdpa':'efficient_attention already enabled',
        'cudnn_latency_ms':float(np.mean(cudnn)),'cudnn_latency_round_sd_ms':float(np.std(cudnn,ddof=1)),
        'cudnn_accuracy_scope':'support seed0 only, all5013 validation queries, predictions5013/5013 agree'}
out={'resolution_results':summary,'engines':engine,'weights_and_gradient_checks':read('checks.json'),
     'code_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in R.glob('*.py')}}
(R/'summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
with (R/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
    keys=[k for k in summary[0] if k not in ['per_class_recall_percent','paired_draw_deltas']]
    w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(summary)
text=['# GPU加速与识别质量快速测试','',
'结论：保留192像素＋原高效SDPA＋CUDA Graph。降低分辨率仅节省约2%–3%的端到端单条延迟，却使Macro-F1下降；不能依据总体准确率略升就认定小图更好。',
'','## 配对协议','',
'私有六分类数据，固定K=16，每类16条，共96条支持。支持draw0、1、2，使用原嵌套抽样规则。同一draw在各尺寸使用完全相同支持ID，各尺寸重新提取支持特征和拟合PCA子空间。每个draw评价全部5013条validation记录，不使用test选参。保持DINOv3-S/16权重、全部12块、LUC第9–12块gamma0.25、末四层读出、2:1融合及子空间规则。未训练，未删层，未量化。',
'',
'输入尺寸只改变各视图的双线性插值目标；保留STFT128和reshape64原表示、逐视图标准化步骤。动态RoPE使用各尺寸原生网格，图捕获前缓存。192像素预处理与原实现逐元素相同，draw0拟合状态与上一轮逐元素相同。',
'',
'RTX4090第二张卡，主机6线程，FP16 autocast。每条信号的双视图合批＋评分向量化＋CUDA Graph。计时含RAM原始数组→双视图→编码→评分→CPU返回，不含采集、加载、支持准备或图捕获。12条固定信号轮换、每轮120次、预热5次，三轮交错。下表准确率/F1为三个支持draw均值±样本SD；耗时为三轮中位数均值±样本SD，两种SD含义不同。',
'','## 分辨率结果','',
'|尺寸|Patch数|Accuracy (%)|Macro-F1 (%)|F1变化(pp)|单条延迟(ms)|延迟降低|',
'|---|---:|---:|---:|---:|---:|---:|']
for a in summary:
    text.append(f"|{a['size']}|{a['patch_tokens']}|{a['accuracy_percent']:.3f} ± {a['accuracy_percent_sd']:.3f}|{a['macro_f1_percent']:.3f} ± {a['macro_f1_percent_sd']:.3f}|{a['macro_f1_delta_pp']:+.3f}|{a['latency_ms']:.3f} ± {a['latency_round_sd_ms']:.3f}|{a['latency_reduction_percent']:.2f}%|")
text+=['','## 类别检查','',
'总体准确率略升不代表所有类别更好。water/noise召回率在本轮各尺寸均为100%；其他类的变化如下（跨三个draw平均召回率，%）。',
'','|尺寸|car|excavation|manual tapping|road breaker|','|---|---:|---:|---:|---:|']
for a in summary:text.append('|'+str(a['size'])+'|'+'|'.join(f'{v:.3f}' for v in a['per_class_recall_percent'][:4])+'|')
text+=['','128像素下excavation平均召回率比192像素降低约1.88个百分点；160像素下manual tapping降低约1.38个百分点。本轮F1更能揭示这种类别间代价。',
'','## 注意力内核与引擎','',
'已由实际PyTorch profiler确认，当前12个块使用scaled_dot_product_attention的efficient_attention后端，并非尚未启用高效注意力。强制同一efficient后端在draw0全部5013条上分数一致。切换cuDNN后端，draw0的5013条预测也全部一致，存在微小浮点评分差。',
'',f"cuDNN后端延迟{np.mean(cudnn):.3f} ± {np.std(cudnn,ddof=1):.3f} ms，对比默认{base['latency_ms']:.3f} ms没有加速。该内核对照只核验draw0，不冒充三组准确率实验。",
'','本机PyTorch构建报告FlashAttention不可用。TensorRT找到兼容的Python3.14 Windows绑定，但NVIDIA运行库为约1.96GB；直接wheel下载停留在256KiB约两分钟，已停止本轮安装。TensorRT未完成安装、转换或推理，不能给出效果结论。test_tensorrt.py仅为未执行的候选脚本，不是可交付验证版。没有修改现有Python环境。',
'','## 结论边界与文件','',
'这是快速验证集试验，不是论文20组测试集结果；不可与论文主表直接拼接比较。三个draw不支持证明统计等效或普遍无损，也没有覆盖K=1、2、4、8。现有证据支持继续使用192像素主模型，不值得为约0.05–0.07ms的额外节省立刻承担表示变更。',
'',
'CUDA Graph减少调度开销后，继续减少patch的收益较小；本轮没有进行新分项剖析，不能将剩余耗时全部归因于某一算子。不能把GPU理论运算量下降比例当作端到端加速比例。',
'',
'权重摘要前后相同，无梯度。原论文、公开项目、数据集未修改或发布。results.json与private_predictions_*.npz包含逐组指标和逐条预测；confirmed_timings.json及timing_checks.json为最终计时及全验证集复核。初次timings.json仅保留过程记录，最终引用confirmed_timings.json（独立保留各模型、RoPE和分类状态缓冲，并在计时前逐条核验）。',
'',
'支持参数、预测及数据索引均留本地，不进入公开仓库。']
(R/'GPU加速与准确率报告.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))
