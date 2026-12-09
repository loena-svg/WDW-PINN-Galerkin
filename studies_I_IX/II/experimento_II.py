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

def save_csv(path,rows):
    if not rows:return
    with open(path,'w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    allsummary=[];noderows=[];allmodes=[]
    cutoffs=[1e-2,1e-3,1e-4,1e-5,1e-6]
    for label in ['B','C']:
        model,ck=load_checkpoint(HERE/'entrada'/('B_L4.pt' if label=='B' else 'C_L4.pt'),label)
        for ngrid in args.grids:
            print(f'[{label}] direct neural evaluation, grid={ngrid}',flush=True)
            x,p,ref,e,eref,ov,L2,assign=analyze(model,ngrid)
            np.savetxt(out/f'II_overlap_{label}_{ngrid}.csv',ov,delimiter=',')
            for idx in range(p.shape[1]):
                allmodes.append({'case':label,'grid':ngrid,'state':idx+1,
                    'energy':float(e[idx]),'galerkin_energy':float(eref[idx]),
                    'energy_abs_err':float(abs(e[idx]-eref[idx])),
                    'L2':float(L2[idx]),'overlap_squared':float(ov[idx,idx]),
                    'best_match':int(assign[idx]+1)})
                for tol in cutoffs:
                    roots=node_diagnostics(x,p[:,idx],tol)
                    roots_ref=node_diagnostics(x,ref[:,idx],tol)
                    noderows.append({'case':label,'grid':ngrid,'state':idx+1,
                        'cutoff':tol,'neural_nodes':len(roots),'galerkin_nodes':len(roots_ref),
                        'expected_nodes':idx,'correct':int(len(roots)==idx),
                        'max_bracket_width':max([r['gap_width'] for r in roots],default=0),
                        'min_local_peak_ratio':min([r['local_peak_ratio'] for r in roots],default=0)})
                    if ngrid==max(args.grids) and tol==1e-4:
                        for index,r in enumerate(roots):
                            allsummary.append({'case':label,'state':idx+1,'zero':index+1,**r})

            if ngrid==max(args.grids):
                fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
                for ax,j in zip(axes,[3,5,6]):
                    ax.plot(x,p[:,j],label='Neural direct',lw=1.4)
                    ax.plot(x,ref[:,j],'--',label='Galerkin',lw=1)
                    ax.set_ylabel(f'State {j+1}');ax.legend()
                axes[-1].set_xlabel('x');fig.tight_layout();fig.savefig(out/f'II_modos_{label}.png',dpi=220);plt.close(fig)
                fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(ov,vmin=0,vmax=1,origin='lower');ax.set(xlabel='Galerkin mode',ylabel='Neural mode',title=f'Overlap squared {label}, {ngrid} points');fig.colorbar(im);fig.savefig(out/f'II_overlap_{label}.png',dpi=220);plt.close(fig)
    save_csv(out/'II_metricas.csv',allmodes)
    save_csv(out/'II_sensibilidade_nodal.csv',noderows)
    save_csv(out/'II_raizes_localizadas.csv',allsummary)
    with open(out/'II_resumo.json','w',encoding='utf8') as f:
        json.dump({'description':'Direct reevaluation of B and C neural checkpoints; no retraining, no interpolation',
                   'grids':args.grids,'thresholds':cutoffs,'qr_note':'QR and Ritz recomputed for each evaluation grid; discretization effects and sign choices may change'},f,indent=2)
    print('Saved to',out)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--grids',nargs='+',type=int,default=[900,2500,5000,10000])
    ap.add_argument('--output',default=str(HERE/'saida'))
    args=ap.parse_args()
    run(args)
