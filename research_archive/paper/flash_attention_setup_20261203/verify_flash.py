"""Run inside the dedicated Linux/WSL PyTorch environment after installation.

Uses synthetic tensors only; validates actual DINO SDPA routing, not accuracy.
No training or model weight changes. Result JSON remains local.
"""
from pathlib import Path
import argparse,json,platform,sys
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',default='cuda:1')
    ap.add_argument('--repo',default='/mnt/c/Users/rong/luc-dino-phi-otdr/src')
    ap.add_argument('--weights',default='/mnt/c/Users/rong/.cache/huggingface/hub/models--timm--vit_small_patch16_dinov3.lvd1689m/snapshots/3bf4720a82ec2066db88137180ff1f83a675cef0/model.safetensors')
    args=ap.parse_args()
    result={'platform':platform.platform(),'torch':torch.__version__,'cuda':torch.version.cuda,
            'flash_compiled':torch.backends.cuda.is_flash_attention_available(),
            'synthetic_smoke_only':True,'accuracy_test_completed':False}
    target=Path(__file__).resolve().parent/'linux_flash_smoke.json'
    try:
        assert result['flash_compiled'],'This PyTorch build does not include Flash SDPA.'
        torch.cuda.set_device(args.device)
        result['gpu']=torch.cuda.get_device_name(args.device)
        with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            q=torch.randn(2,6,149,64,device=args.device,dtype=torch.float16)
            a=torch.nn.functional.scaled_dot_product_attention(q,q,q)
            torch.cuda.synchronize()
            assert torch.isfinite(a).all()
        result['forced_flash_tensor_test']=True
        sys.path.insert(0,args.repo)
        from luc_dino.encoder import load_backbone,encode_images
        model=load_backbone(args.weights,args.device)
        torch.manual_seed(20261203)
        image=torch.randn(2,3,192,192,device=args.device)
        with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for _ in range(3):out=encode_images(model,image)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                out=encode_images(model,image)
            torch.cuda.synchronize()
        result['attention_ops']=[e.key for e in prof.key_averages() if 'attention' in e.key]
        result['actual_flash_op_seen']=any('_scaled_dot_product_flash_attention' in s for s in result['attention_ops'])
        assert result['actual_flash_op_seen'],'Profiler did not show Flash SDPA.'
        result['features_shape']=list(out.shape)
        result['features_finite']=bool(torch.isfinite(out).all())
        result['no_gradients']=all(p.grad is None for p in model.parameters())
        assert result['features_finite'] and result['no_gradients']
        result['state']='smoke_passed_full_benchmark_pending'
    except Exception as exc:
        result['state']='failed';result['error']=str(exc)
        raise
    finally:
        target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
