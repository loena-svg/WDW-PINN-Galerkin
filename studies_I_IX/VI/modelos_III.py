import math
import torch
from torch import nn

class Model(nn.Module):
    def __init__(self,mode,hidden=128,layers=4,fourier=12,nstates=10):
        super().__init__();self.mode=mode;self.fourier=fourier;self.nstates=nstates
        nin=1+2*fourier
        blocks=[nn.Linear(nin,hidden),nn.Tanh()]
        for _ in range(layers-1):blocks += [nn.Linear(hidden,hidden),nn.Tanh()]
        blocks += [nn.Linear(hidden,nstates)]
        self.net=nn.Sequential(*blocks)
        for p in self.modules():
            if isinstance(p,nn.Linear):nn.init.xavier_normal_(p.weight);nn.init.zeros_(p.bias)

    def forward(self,x,L):
        z=x/L
        j=torch.arange(1,self.fourier+1,dtype=x.dtype,device=x.device)[None,:]
        features=torch.cat([z,torch.sin(math.pi*z*j),torch.cos(math.pi*z*j)],dim=1)
        correction=self.net(features)
        if self.mode=='direct':return z*(1-z)*correction
        if self.mode=='seeded':
            k=torch.arange(1,self.nstates+1,dtype=x.dtype,device=x.device)[None,:]
            return torch.sin(math.pi*z*k)+z*(1-z)*correction
        raise ValueError(self.mode)

