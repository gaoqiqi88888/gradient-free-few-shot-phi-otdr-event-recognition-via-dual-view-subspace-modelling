"""Inspect actual extraction dtype and replay cached readouts with loaded weights."""
from pathlib import Path
import importlib.util,json,hashlib
import torch
import torch.nn.functional as F
import numpy as np
import timm
from safetensors.torch import load_file
R=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('attention_source',R.parent/'otdr_time_attention_20261130_1513/run_attention.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
torch.set_num_threads(4);torch.cuda.set_device(1)
torch.backends.cuda.matmul.allow_tf32=False
protocol=json.loads((R/'protocol.json').read_text(encoding='utf-8'))
checks=[]
with torch.inference_mode():
    for name,size in [('dinov2',168),('dinov3',192)]:
        if name=='dinov2':model=a.screen.load_backbone(torch.device('cuda:1'))
        else:
            model=timm.create_model('vit_small_patch16_dinov3',pretrained=False,num_classes=0,img_size=size,dynamic_img_size=True)
            model.load_state_dict(load_file(protocol['checkpoint']),strict=True);model.eval().cuda(1)
        im=a.screen.make_images(a.TRACES[a.SPLITS['test'][:24]],'log_stft',size,torch.device('cuda:1'))
        with torch.autocast('cuda',dtype=torch.float16):
            if name=='dinov2':layers=model.get_intermediate_layers(im,n=[8,9,10,11],norm=False)
            else:layers=model.forward_intermediates(im,indices=[8,9,10,11],norm=False,output_fmt='NLC',intermediates_only=True)
            mean=torch.stack(layers).mean(0)
            out=F.normalize(mean.float(),dim=-1).half().cpu().numpy()
        cache=(R.parent/'reshape_grid20_20261130/features/test/log_stft_native.npy') if name=='dinov2' else R/'features/dinov3_test_log_stft.npy'
        ref=np.load(cache,mmap_mode='r')[:24]
        err=float(np.max(np.abs(out.astype(np.float32)-ref.astype(np.float32))))
        assert err<1e-5
        checks.append(dict(model=name,layer_dtypes=[str(x.dtype) for x in layers],mean_dtype=str(mean.dtype),cached_dtype='float16',max_replay_error=err))
        del model;torch.cuda.empty_cache()
(R/'checks/precision.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
assert all(item['mean_dtype']=='torch.float32' for item in checks)
snapshot=R/'checks/protocol_before_precision_note.json'
if not snapshot.exists():snapshot.write_bytes((R/'protocol.json').read_bytes())
protocol['initial_script_sha256']=protocol.get('initial_script_sha256',protocol['script_sha256'])
protocol['script_sha256']=hashlib.sha256((R/'run_comparison.py').read_bytes()).hexdigest()
protocol['readout']='Raw block outputs8-11 before final norm; measured FP32 residual outputs and mean under FP16 autocast; FP32 token L2; FP16 cache. No per-layer L2; exclude CLS/registers.'
protocol['precision_note_correction']='Post-run dtype instrumentation corrected the initial descriptive FP16-mean phrase. Executed operations and all results unchanged; original protocol preserved in checks/protocol_before_precision_note.json; exact native-cache replay for both backbones.'
(R/'protocol.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(checks),flush=True)
