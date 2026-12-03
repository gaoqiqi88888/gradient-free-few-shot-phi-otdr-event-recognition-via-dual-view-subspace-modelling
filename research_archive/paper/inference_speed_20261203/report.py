from pathlib import Path
import json,csv,statistics,hashlib
R=Path(__file__).resolve().parent
read=lambda n:json.loads((R/n).read_text(encoding='utf-8'))
cpu=read('cpu_confirmation.json');gpu=read('gpu_confirmation.json')
assert cpu['queries']==gpu['queries']
rows=[]
for device,result in [('CPU',cpu),('GPU',gpu)]:
    base=result['latency_summary']['baseline']['round_median_mean_ms']
    for method,rec in result['latency_summary'].items():
        lat=rec['round_median_mean_ms'];check=result['checks'][method]
        rows.append({'device':device,'method':method,'latency_ms':lat,'round_median_sd_ms':rec['round_median_sd_ms'],'all_repeats_mean_ms':rec['all_samples_mean_ms'],'speedup':base/lat,'latency_reduction_percent':(1-lat/base)*100,**check})
with (R/'confirmed_summary.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
code={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['test_speed.py','test_engines.py','confirm.py','report.py']}
summary={'rows':rows,'all_cpu_candidates_600_agree':all(v['prediction_agreements']==600 for v in cpu['checks'].values()),'all_gpu_candidates_600_agree':all(v['prediction_agreements']==600 for v in gpu['checks'].values()),'weights_unchanged':cpu['weights_unchanged'] and gpu['weights_unchanged'],'gradient_updates':0,'support_seed':0,'K':16,'code_sha256':code,'not_full_twenty_draw_validation':True}
(R/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
labels={'baseline':'原实现，双视图分别执行','fused_vector':'双视图合批＋评分向量化','OpenVINO_FP32':'OpenVINO FP32＋合批＋向量化','CUDA_Graph':'CUDA Graph＋固定位置编码缓存＋合批＋向量化'}
lines=['# LUC-DINO CPU / GPU 单条推理优化实验','',
'本轮只修改实验执行方式，不改论文、公开项目、主干权重、LUC校正、图像分辨率或分类规则。无神经训练、量化或删层。全部源数据、拟合状态和导出模型留本地。','',
'硬件：CPU Intel i9-13900K；GPU第二张RTX4090，避开桌面占用。主要比较来自本轮同一环境下的基线，不能把与历史计时的变化全部归因于优化。','',
'## 三轮交错确认结果','',
'每轮先预热5次，再对12条固定验证记录轮换测40次；表中延迟为三轮中位数的均值±样本标准差。它衡量稳态单条信号从RAM原始数组到六类评分返回CPU的延迟，包含视图生成、编码、PCA残差评分和CPU结果回传。加载、拟合、导出、编译和预热另计。','',
'|设备|方案|单条延迟(ms)|相对本轮原实现|预测一致数|','|---|---|---:|---:|---:|']
for row in rows:lines.append(f"|{row['device']}|{labels[row['method']]}|{row['latency_ms']:.2f} ± {row['round_median_sd_ms']:.2f}|{row['speedup']:.2f}×|{row['prediction_agreements']}/600|")
lines+=['','CPU原实现6线程，PyTorch组合方案8线程，OpenVINO6线程；GPU主机6线程。双视图batch2仅指同一信号的两个视图，不等待另一条信号。','',
'## 筛选与瓶颈','',
'CPU完整扫描1/2/4/6/8线程与四种执行组合，共20项；GPU测试四种执行组合。全部初筛120条预测均一致。CPU单线程明显慢于4–8线程，因此减少线程并未带来当前硬件上的优势。','',
'分项计时采用6线程，分项有独立同步边界，不能机械相加为端到端耗时：','',
'|分项|CPU中位数(ms)|GPU中位数(ms)|','|---|---:|---:|']
cc,gc=read('cpu_components.json'),read('gpu_components.json')
for k,label in [('two_view_preprocess','双视图预处理'),('encoder_two_calls','编码器两次调用'),('encoder_batch2','编码器合并batch2'),('score_loop','原逐类评分'),('score_vector','向量化评分')]:lines.append(f"|{label}|{cc[k]['median_ms']:.3f}|{gc[k]['median_ms']:.3f}|")
lines+=['','主要瓶颈为视觉编码器；GPU还存在大量小算子调度开销。合批减少重复调用；向量化减少逐类小矩阵操作；CUDA Graph预先记录固定计算图并重放，减少主机调度。','',
'## 数值与方法边界','',
'K16、支持draw0，共96条训练支持。每个设备分别拟合一次PCA状态并固定，优化方法和该设备原实现共用状态。扩展检查为六类各100条验证记录，总600条；没有用测试分区调优。CPU与GPU参考状态/精度不同，本报告不把跨设备预测差异归因于推理优化。','']
for row in rows:
    if row['method']!='baseline':lines.append(f"- {row['device']} {labels[row['method']]}：最大六类评分绝对差{row['max_score_abs_error']:.9g}，预测{row['prediction_agreements']}/600一致。")
lines+=['','这说明在已测600条和一个支持draw上未改变分类决定，不等于全数据、全部20组支持或任意输入的严格等价。优化执行顺序会产生微小分数差，边界样本仍需完整复核。权重摘要前后相同，没有梯度更新。','',
'OpenVINO直接从包含LUC钩子和四层读出的PyTorch图转换，固定输入为2×3×192×192，并强制FP32推理；并未用原版DINO替换。无需另外导出ONNX来重复相同路径。','',
'CUDA Graph首次捕获失败原因是动态RoPE创建CPU坐标并拷贝到GPU。后续缓存原生12×12patch网格位置编码；缓存值与即时计算逐元素一致，再捕获编码器和评分。预处理仍在图外。此图绑定输入尺寸、设备和类别状态；更换支持集必须重建状态和图，不能继续复用旧图。图及其静态输入缓冲不适合未经同步的并发共享。','',
'## 内存与启动代价','',
'逐方案的进程RSS和CUDA allocated峰值记录在原始JSON中。多方案在同一进程轮换，内存分配器保留缓存；OpenVINO确认进程同时保留Torch模型，GPU确认进程同时保留普通模型和图模型。不能用这些峰值直接推断优化后的最低部署RAM，也不据此宣称内存节省。','',
f"OpenVINO模型转换耗时约{read('openvino_conversion.json')['conversion_s']:.3f}s；每个线程配置的编译时间分别保存在openvino_rows.json。CUDA图捕获约{read('cuda_graph.json')['capture_s']:.4f}s，不包含加载、预热、位置缓存和类别拟合。以上均为当前缓存/运行环境下观察，不是完整冷启动。",'',
'## 建议','',
'CPU可先保留无需新增运行库的双视图合批和向量化；需要进一步降低延迟时使用OpenVINO FP32。GPU优先采用合批、向量化和CUDA Graph，但在支持集切换时重新捕获。当前收益不需要重新训练，也不破坏零目标神经梯度更新定义。','',
'仍不应宣称比小CNN推理更快，也不能从工作站结果推出嵌入式功耗优势。若要写进论文，应对选定部署路径补齐20组支持和完整查询核验，并将部署优化与LUC科学贡献分开报告。','',
'文件：cpu_rows.json/gpu_rows.json为初筛，openvino_rows.json/cuda_graph.json为引擎筛选，cpu_confirmation.json/gpu_confirmation.json为三轮及600条确认，confirmed_summary.csv为最终汇总。']
(R/'推理优化测试报告.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps(summary,indent=2))
