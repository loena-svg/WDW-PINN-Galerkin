"""Experiment II: direct neural reevaluation of original B and C checkpoints.
No network training and no spline interpolation. Python 3.11/3.12.
"""
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
M=6*(0.27+2)/0.9999
K=-1; LAM=-1.0

class BNet(torch.nn.Module):
    def __init__(self, sd,L=4.):
        super().__init__(); self.L=L
        weights=[(k,v) for k,v in sd.items() if k.endswith('.weight')]
        widths=[w.shape[0] for k,w in weights]
        layers=[]
        for i,(k,w) in enumerate(weights):
            inp=w.shape[1]; out=w.shape[0]
            layers.append(torch.nn.Linear(inp,out))
            if i<len(weights)-1: layers.append(torch.nn.Tanh())
        self.net=torch.nn.Sequential(*layers)
        self.fourier=(weights[0][1].shape[1]-1)//2
        self.nstates=widths[-1]
        self.load_state_dict(sd,strict=True)
    def forward(self,x):
        feats=[2*x/self.L-1]
        for j in range(1,self.fourier+1):
            feats.extend([torch.sin(j*math.pi*x/self.L),torch.cos(j*math.pi*x/self.L)])
        y=self.net(torch.cat(feats,axis=1))
        sin=torch.cat([torch.sin((j+1)*math.pi*x/self.L) for j in range(self.nstates)],axis=1)
        return sin+x*(self.L-x)*y

class CNet(torch.nn.Module):
    def __init__(self,sd,L=4.):
        super().__init__();self.L=L
        weights=[(k,v) for k,v in sd.items() if k.endswith('.weight')]
        layers=[]
        for i,(k,w) in enumerate(weights):
            layers.append(torch.nn.Linear(w.shape[1],w.shape[0]))
            if i<len(weights)-1:layers.append(torch.nn.Tanh())
        self.net=torch.nn.Sequential(*layers)
        self.fourier=(weights[0][1].shape[1]-1)//2
        self.load_state_dict(sd,strict=True)
    def forward(self,x):
        z=x/self.L
        ks=torch.arange(1,self.fourier+1,device=x.device,dtype=x.dtype)[None,:]
        feat=torch.cat([z,torch.sin(math.pi*z*ks),torch.cos(math.pi*z*ks)],axis=1)
        return z*(1-z)*self.net(feat)

def load_checkpoint(path,label):
    try: obj=torch.load(path,map_location='cpu',weights_only=True)
    except Exception as e: raise RuntimeError('Could not load trusted checkpoint: '+str(e)) from e
    sd=obj['model_state'] if label=='B' else obj['state_dict']
    model=BNet(sd) if label=='B' else CNet(sd)
    return model.double().eval(),obj

def galerkin(x,n=10,nbasis=150):
    L=x[-1];j=np.arange(1,nbasis+1)
    phi=np.sqrt(2/L)*np.sin(np.outer(x,j*math.pi/L))

    w=np.full(len(x),x[1]-x[0]);w[[0,-1]]*=.5
    X=phi.T@((w*x)[:,None]*phi)
    H=np.diag((j*math.pi/L)**2+M*M*(2*K/(.27+2)))-4*M*LAM*X
    lam,v=eigh(H,subset_by_index=(0,n-1)); P=phi@v
    return lam/(2*M),P

def analyze(model, ngrid):
    L=model.L;x=np.linspace(0,L,ngrid); dx=x[1]-x[0]
    w=np.full(ngrid,dx);w[[0,-1]]*=.5
    with torch.no_grad():
        y=model(torch.from_numpy(x[:,None])).numpy()

    yw=np.sqrt(w)[:,None]*y
    qtmp, _=np.linalg.qr(yw,mode='reduced')
    Q=qtmp/np.sqrt(w)[:,None]
    dQ=np.gradient(Q,dx,axis=0,edge_order=2)
    U=M*M*(2*K/(.27+2))-4*M*LAM*x
    H=dQ.T@(w[:,None]*dQ)+Q.T@((w*U)[:,None]*Q)
    e,v=eigh(.5*(H+H.T))
    p=Q@v
    eref,pref=galerkin(x,len(e))
    overlap=p.T@(w[:,None]*pref)
    assignment=linear_sum_assignment(-np.abs(overlap)**2)[1]

    for j in range(len(e)):
        if overlap[j,j]<0: p[:,j]*=-1
    overlap=p.T@(w[:,None]*pref)
    L2=np.sqrt(np.sum(w[:,None]*(p-pref)**2,axis=0))
    return x,p,pref,e/(2*M),eref,np.abs(overlap)**2,L2,assignment

def node_diagnostics(x,y,cutoff):

    h=cutoff*np.max(np.abs(y)); good=np.abs(y)>h
    z=y[good];loc=x[good]; sign=np.sign(z)
    changes=np.flatnonzero(sign[1:]!=sign[:-1])
    roots=[]
    for i in changes:

        r=(loc[i]+loc[i+1])/2
        lo=max(0,np.searchsorted(x,r-.025*(x[-1]-x[0])))
        hi=min(len(x),np.searchsorted(x,r+.025*(x[-1]-x[0])))
        roots.append({'x':float(r),'gap_width':float(loc[i+1]-loc[i]),
                      'local_peak_ratio':float(np.max(np.abs(y[lo:hi]))/max(np.max(np.abs(y)),1e-300))})
    return roots

