"""The two tested local waveform networks and their training schedule."""
import math,random
import numpy as np
import torch
from torch import nn

class Small1DCNN(nn.Module):
    def __init__(self,num_classes=6):
        super().__init__()
        self.features=nn.Sequential(nn.Conv1d(1,16,15,2,7,bias=False),nn.BatchNorm1d(16),nn.ReLU(),nn.MaxPool1d(4),nn.Conv1d(16,32,9,2,4,bias=False),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(4),nn.Conv1d(32,64,5,2,2,bias=False),nn.BatchNorm1d(64),nn.ReLU(),nn.AdaptiveAvgPool1d(1))
        self.classifier=nn.Linear(64,num_classes)
    def forward(self,x):return self.classifier(self.features(x).squeeze(-1))

class CNNLSTM(nn.Module):
    def __init__(self,num_classes=6):
        super().__init__()
        def block(a,b,k,s):return nn.Sequential(nn.Conv1d(a,b,k,s,k//2,bias=False),nn.BatchNorm1d(b),nn.ReLU())
        self.cnn=nn.Sequential(block(1,32,9,4),block(32,64,7,4))
        self.lstm=nn.LSTM(64,64,batch_first=True)
        self.head=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Dropout(.15),nn.Linear(128,num_classes))
    def forward(self,x):
        _,(h,_)=self.lstm(self.cnn(x).transpose(1,2));return self.head(h[-1])

BUILDERS={'1D-CNN':Small1DCNN,'CNN-LSTM':CNNLSTM}
def normalize(x):
    x=x-x.mean(1,keepdim=True)
    return x/x.square().mean(1,keepdim=True).sqrt().clamp_min(1e-6)

def train(builder,x,y,support,seed,k,lr,updates,device):
    """Supervised baselines only. LUC-DINO never calls this function."""
    ts=70000+seed*10+k
    random.seed(ts);np.random.seed(ts);torch.manual_seed(ts);torch.cuda.manual_seed_all(ts)
    model=builder(num_classes=6).to(device);model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    rng=np.random.default_rng(71000+seed*10+k)
    byclass={c:np.asarray([i for i in support if y[i]==c]) for c in range(6)}
    for t in range(updates):
        ids=np.concatenate([rng.choice(byclass[c],11,replace=True) for c in range(6)])
        ids=ids[rng.permutation(len(ids))[:64]]
        xx=normalize(torch.from_numpy(np.asarray(x[ids],np.float32)).to(device))
        xx=xx*torch.empty((64,1),device=device).uniform_(.9,1.1)+torch.randn_like(xx)*.02
        yy=torch.from_numpy(y[ids].astype(np.int64)).to(device)
        for group in opt.param_groups:group['lr']=lr*.5*(1+math.cos(math.pi*t/max(1,updates-1)))
        opt.zero_grad(set_to_none=True)
        loss=nn.functional.cross_entropy(model(xx.unsqueeze(1)),yy)
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
    return model

@torch.inference_mode()
def predict(model,x,ids,device,batch_size=256):
    model.eval();out=[]
    for start in range(0,len(ids),batch_size):
        xx=normalize(torch.from_numpy(np.array(x[ids[start:start+batch_size]],dtype=np.float32)).to(device))
        out.append(model(xx.unsqueeze(1)).argmax(1).cpu().numpy())
    return np.concatenate(out)
