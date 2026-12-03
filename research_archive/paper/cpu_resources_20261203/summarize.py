from pathlib import Path
import json,math,statistics,csv
R=Path(__file__).resolve().parent
assert (R/'complete.json').exists()
rows=[];records={}
for method in ['LUC-DINO','1D-CNN']:
    rr=[json.loads((R/f'{method}_seed{s}.json').read_text()) for s in range(3)];records[method]=rr
    assert all(not x['cuda_initialized'] and x['threads']==6 and x['device']=='cpu' for x in rr)
    values={
      'preparation_s':[x['preparation']['seconds'] for x in rr],
      'single_query_ms':[x['inference']['1']['mean_s']*1000 for x in rr],
      'batch24_ms':[x['inference']['24']['mean_s']*1000 for x in rr],
      'batch24_per_trace_ms':[x['inference']['24']['mean_s']*1000/24 for x in rr],
      'preparation_peak_process_RSS_MiB':[x['preparation']['rss_peak_MiB'] for x in rr],
      'preparation_increment_RSS_MiB':[x['preparation']['rss_increment_MiB'] for x in rr],
      'single_query_peak_process_RSS_MiB':[x['inference']['1']['memory']['rss_peak_MiB'] for x in rr],
      'batch24_peak_process_RSS_MiB':[x['inference']['24']['memory']['rss_peak_MiB'] for x in rr],
      'model_load_s':[x.get('model_load',{}).get('seconds',0) for x in rr],
      'warmup_s':[x['warmup_s'] for x in rr],
      'data_load_s':[x['data_load']['seconds'] for x in rr],
      'measured_first_ready_s':[x['data_load']['seconds']+x.get('model_load',{}).get('seconds',0)+x['warmup_s']+x['preparation']['seconds'] for x in rr],
      'parameter_MiB':[x['network_bytes']/2**20 for x in rr],
      'class_state_MiB':[x['state_bytes']/2**20 for x in rr]}
    for metric,v in values.items():rows.append({'method':method,'metric':metric,'mean':statistics.mean(v),'sample_sd':statistics.stdev(v),'min':min(v),'max':max(v)})
for s in range(3):
    assert records['LUC-DINO'][s]['support_ids']==records['1D-CNN'][s]['support_ids']
    assert records['LUC-DINO'][s]['query_ids']==records['1D-CNN'][s]['query_ids']
assert all(x['weights_unchanged'] and x['no_gradients'] for x in records['LUC-DINO'])
with (R/'summary.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lookup={(x['method'],x['metric']):x for x in rows}
def value(method,metric):return lookup[method,metric]['mean']
gain=value('1D-CNN','preparation_s')-value('LUC-DINO','preparation_s')
delta=(value('LUC-DINO','single_query_ms')-value('1D-CNN','single_query_ms'))/1000
cross= gain/delta
delta_batch=(value('LUC-DINO','batch24_per_trace_ms')-value('1D-CNN','batch24_per_trace_ms'))/1000
receipt={'preparation_saved_s':gain,'preparation_reduction_percent':gain/value('1D-CNN','preparation_s')*100,'single_inference_ratio':value('LUC-DINO','single_query_ms')/value('1D-CNN','single_query_ms'),'warm_sequential_break_even_queries_estimate':cross,'warm_batch24_break_even_queries_estimate':gain/delta_batch,'gpu_reference_agreements':[x['gpu_reference_agreement_120'] for x in records['LUC-DINO']],'CPU_CNN_sanity_correct_120':[x['sanity_query_correct'] for x in records['1D-CNN']],'CPU_LUC_sanity_correct_120':[x['sanity_query_correct'] for x in records['LUC-DINO']],'matched_support_and_query_sets':True,'cuda_never_initialized':True,'LUC_weights_unchanged_no_gradients':True,'three_pairs_only':True}
totals={}
for n in [1,100,1000]:
    totals[str(n)]={m:value(m,'preparation_s')+n*value(m,'single_query_ms')/1000 for m in records}
receipt['estimated_warm_prepare_plus_sequential_queries_s']=totals
(R/'summary.json').write_text(json.dumps({'metrics':rows,'comparison':receipt},indent=2),encoding='utf-8')
print(json.dumps({'key_metrics':[x for x in rows if x['metric'] in ['preparation_s','single_query_ms','batch24_ms','preparation_peak_process_RSS_MiB','preparation_increment_RSS_MiB','model_load_s','warmup_s','measured_first_ready_s']],'comparison':receipt},indent=2))
def fmt(m,k):
    x=lookup[m,k];return f"{x['mean']:.3f} ± {x['sample_sd']:.3f}"
lines=['# 本机纯CPU资源对比：三组配对快速测试','',
'环境：Intel Core i9-13900K，24核/32线程，约128 GiB RAM；两方法均6个计算线程、1个inter-op线程。CUDA不可见且所有运行均确认未初始化CUDA。此工作站CPU并非嵌入式低功耗处理器。','',
'协议：六类私有数据，K=16，共96条支持样本；支持seed0/1/2。相同120条验证查询。每方法每seed单独进程、顺序执行；LUC从原始RAM信号生成两视图并编码/PCA，无缓存。CNN从随机初始化训练900次AdamW更新，lr0.001，保留既有数据增强和余弦调度。不是全训练集CNN训练。','',
'| 指标 | LUC-DINO | 1D-CNN |','|---|---:|---:|']
for label,k in [('支持准备/训练(s)','preparation_s'),('单条查询(ms)','single_query_ms'),('24条批量查询(ms)','batch24_ms'),('批量平均每条(ms)','batch24_per_trace_ms'),('准备阶段进程峰值RSS(MiB)','preparation_peak_process_RSS_MiB'),('准备阶段相对起点RSS增量(MiB)','preparation_increment_RSS_MiB'),('单条推理进程峰值RSS(MiB)','single_query_peak_process_RSS_MiB'),('24条推理进程峰值RSS(MiB)','batch24_peak_process_RSS_MiB'),('模型单独加载(s)','model_load_s'),('预热(s)','warmup_s'),('计时I/O+加载+预热+准备(s)','measured_first_ready_s')]:
    lines.append(f'|{label}|{fmt("LUC-DINO",k)}|{fmt("1D-CNN",k)}|')
lines+=['','均值±样本标准差跨3组支持抽样。推理每组每batch先预热3次，再测10次；表中先组内平均，再跨组汇总。CNN模型创建已计入训练时间，因此单独加载列记0。',
'','模型加载、数据读取和预热与正式warm准备分开报告。首次就绪相加值不包含Python进程启动/import，操作系统文件缓存也未清空，不是完整冷启动测量。LUC主干以FP32在CPU执行，输出token仍经FP16往返；CUDA论文运行使用autocast，不能声称逐位相同。',
'',f'GPU既有参考预测与CPU LUC在每组120条查询的一致数：{receipt["gpu_reference_agreements"]}。此小样本检查只验证运行与数值迁移，不能替代全量准确率评测；CNN在CPU重新训练，随机数与数值路径也不等同于GPU。',
'',f'平均支持准备节省{gain:.3f}s（{receipt["preparation_reduction_percent"]:.2f}%），单条查询耗时约为CNN的{receipt["single_inference_ratio"]:.1f}倍。',
f'用实测均值估算warm准备加连续单条查询，总耗时交点约{cross:.0f}条；按24条batch的每条吞吐估算约{gain/delta_batch:.0f}条。这是线性成本估算，非额外批量负载实测；只在本配置和相同数据规模下解释。','',
'峰值RAM为每5ms采样的整个进程RSS，含Python/runtime、权重、缓存及内存分配器，并非孤立模型内存。阶段增量受预热后内存复用影响，不能解释为模型只需该增量RAM。不同运行时的进程RAM不可直接与先前CUDA allocated显存表相减。','',
'结论：本机无GPU时两方法均可运行；LUC保留快速支持拟合的优势，但查询成本更高。当前证据仍主要支持有限标注下的识别质量与零目标神经梯度更新，不支持笼统的低算力、低内存、低功耗优势。嵌入式部署需要实际设备测试。','',
'未修改论文、私有数据或公开仓库；全部逐样本文件与支持索引仅留本地。']
lines+=['','交叉设备核验补充：三组支持索引及120条查询索引均与先前RTX4090资源测试协议逐项一致。CPU随机PCA与CUDA随机PCA即使使用同一seed也不保证生成相同随机矩阵，另有FP32/混合精度差异。上述预测差异未进行逐因素归因，不应全部归因于浮点误差。当前未完成CPU全量准确率测试。']
(R/'CPU对比报告.md').write_text('\n'.join(lines),encoding='utf-8')
