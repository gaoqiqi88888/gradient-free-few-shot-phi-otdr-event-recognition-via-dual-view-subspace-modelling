"""DINOv3-S/16 with deterministic late-block update correction.

The implementation changes forward states only. It does not modify weights,
attention kernels, RoPE or the pretrained model's prefix-token configuration.
"""
from pathlib import Path
import hashlib
import torch
from torch.nn import functional as F

WEIGHTS_SHA256 = '2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040'
WEIGHTS_REPOSITORY = 'timm/vit_small_patch16_dinov3.lvd1689m'
WEIGHTS_REVISION = '3bf4720a82ec2066db88137180ff1f83a675cef0'

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def correct_update(x,y,gamma=.25,prefix=5):
    """Remove gamma of the patch update projected on its mean direction."""
    delta=y[:,prefix:]-x[:,prefix:]
    direction=F.normalize(delta.mean(1),dim=-1,eps=1e-12)
    correction=gamma*(delta*direction[:,None]).sum(-1,keepdim=True)*direction[:,None]
    out=y.clone();out[:,prefix:]-=correction
    return out

def load_backbone(weights,device='cpu',gamma=.25,blocks=(9,10,11,12)):
    import timm
    from safetensors.torch import load_file
    if sha256(weights)!=WEIGHTS_SHA256:
        raise ValueError('Checkpoint hash differs from the manuscript DINOv3-S/16 weights.')
    if not 0<=gamma<=1 or any(b not in range(1,13) for b in blocks) or len(set(blocks))!=len(blocks):
        raise ValueError('gamma must be in [0,1]; blocks must be unique one-based indices in 1..12.')
    model=timm.create_model('vit_small_patch16_dinov3',pretrained=False,num_classes=0,img_size=192,dynamic_img_size=True)
    model.load_state_dict(load_file(str(weights)),strict=True)
    model.eval().to(device);model.requires_grad_(False)
    if model.num_prefix_tokens!=5:raise ValueError('Expected one class and four register tokens.')
    model.luc_config={'gamma':float(gamma),'blocks':list(blocks),'image_size':192,'weights_sha256':WEIGHTS_SHA256}
    # Hook each complete block, so corrected output becomes the next block input.
    model.luc_handles=[]
    if gamma:
        for b in blocks:
            model.luc_handles.append(model.blocks[b-1].register_forward_hook(
                lambda module,args,output:correct_update(args[0],output,gamma,5)))
    return model

@torch.inference_mode()
def encode_images(model,images):
    with torch.autocast(device_type=images.device.type,dtype=torch.float16,enabled=images.is_cuda):
        layers=model.forward_intermediates(images,indices=[8,9,10,11],norm=False,output_fmt='NLC',intermediates_only=True)
        tokens=F.normalize(torch.stack(layers).mean(0).float(),dim=-1)
    # Match the original FP16 cache, even for direct (uncached) inference.
    return tokens.half().float()
